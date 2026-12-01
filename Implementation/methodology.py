import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataset_download import save_json

SEEDS = [42, 43, 44, 45, 46]
ABLATIONS = ['full', 'no_triplet', 'no_diffusion', 'no_transformer', 'no_vae', 'no_fusion']
BASELINES = {'resnet50': 'resnet50', 'densenet121': 'densenet121', 'efficientnet_b0': 'efficientnet_b0', 'vit_b16': 'vit_base_patch16_224', 'swin_t': 'swin_tiny_patch4_window7_224'}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class UltrasoundDataset(Dataset):
    def __init__(self, rows, roi_index, augment=False, rotation=15):
        self.rows = rows
        self.roi_index = roi_index
        self.augment = augment
        self.rotation = rotation
        for row in rows:
            if row['id'] not in roi_index:
                raise ValueError(f'ROI missing: {row["id"]}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.imread(self.roi_index[row['id']]['roi'], cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (128, 128):
            raise ValueError(f'Invalid ROI: {row["id"]}')
        if self.augment:
            matrix = cv2.getRotationMatrix2D((63.5, 63.5), random.uniform(-self.rotation, self.rotation), 1)
            image = cv2.warpAffine(image, matrix, (128, 128), borderMode=cv2.BORDER_REFLECT_101)
            if random.random() < .5:
                image = cv2.flip(image, 1)
            if random.random() < .5:
                image = cv2.flip(image, 0)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0) / 255
        return tensor, torch.tensor(row['label'], dtype=torch.long)


def loader(rows, index, batch, workers, train=False, seed=42, rotation=15):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(UltrasoundDataset(rows, index, train, rotation), batch_size=batch, shuffle=train, num_workers=workers, pin_memory=torch.cuda.is_available(), generator=generator, persistent_workers=workers > 0)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU(), nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU())

    def forward(self, x):
        return self.layers(x)


class SpatialVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(ConvBlock(1, 32, 2), ConvBlock(32, 64, 2), ConvBlock(64, 128, 2), ConvBlock(128, 256, 2))
        self.mean = nn.Conv2d(256, 256, 1)
        self.logvar = nn.Conv2d(256, 256, 1)
        layers = []
        for cin, cout in [(256, 128), (128, 64), (64, 32), (32, 16)]:
            layers.extend([nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.GroupNorm(8, cout), nn.SiLU()])
        self.decoder = nn.Sequential(*layers, nn.Conv2d(16, 1, 3, 1, 1), nn.Sigmoid())

    def encode(self, x):
        h = self.encoder(x)
        return self.mean(h), self.logvar(h).clamp(-12, 8)

    def sample(self, mean, logvar):
        return mean + torch.randn_like(mean) * torch.exp(.5 * logvar)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.sample(mean, logvar)
        return self.decoder(z), mean, logvar, z


class TimeEmbedding(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim
        self.projection = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        freqs = torch.exp(-math.log(10000) * torch.arange(self.dim // 2, device=t.device) / (self.dim // 2 - 1))
        phase = t.float()[:, None] * freqs[None, :]
        return self.projection(torch.cat([phase.sin(), phase.cos()], dim=1))


class TimeBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = ConvBlock(cin, cout)
        self.time = nn.Linear(256, cout)
        self.out = nn.Sequential(nn.GroupNorm(8, cout), nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.conv(x) + self.time(t)[:, :, None, None]
        return self.out(h) + self.skip(x)


class LatentUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = TimeEmbedding()
        self.input = nn.Conv2d(256, 64, 3, padding=1)
        self.down1 = TimeBlock(64, 64)
        self.downsample1 = nn.Conv2d(64, 128, 4, 2, 1)
        self.down2 = TimeBlock(128, 128)
        self.downsample2 = nn.Conv2d(128, 256, 4, 2, 1)
        self.middle = TimeBlock(256, 256)
        self.attention = nn.MultiheadAttention(256, 8, batch_first=True)
        self.norm = nn.LayerNorm(256)
        self.up1 = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        self.decode1 = TimeBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.decode2 = TimeBlock(128, 64)
        self.output = nn.Conv2d(64, 256, 3, padding=1)

    def forward(self, z, t):
        time = self.time(t)
        a = self.down1(self.input(z), time)
        b = self.down2(self.downsample1(a), time)
        h = self.middle(self.downsample2(b), time)
        tokens = h.flatten(2).transpose(1, 2)
        norm = self.norm(tokens)
        tokens = tokens + self.attention(norm, norm, norm, need_weights=False)[0]
        h = tokens.transpose(1, 2).reshape_as(h)
        h = self.decode1(torch.cat([self.up1(h), b], 1), time)
        h = self.decode2(torch.cat([self.up2(h), a], 1), time)
        return self.output(h)


class LatentDiffusion(nn.Module):
    def __init__(self, steps=1000, refine_steps=4):
        super().__init__()
        self.unet = LatentUNet()
        self.steps = steps
        self.refine_steps = refine_steps
        beta = torch.linspace(1e-4, .02, steps)
        self.register_buffer('alpha_bar', torch.cumprod(1 - beta, 0))

    def training_loss(self, z):
        t = torch.randint(0, self.steps, (z.shape[0],), device=z.device)
        noise = torch.randn_like(z)
        alpha = self.alpha_bar[t].view(-1, 1, 1, 1)
        noisy = alpha.sqrt() * z + (1 - alpha).sqrt() * noise
        return F.mse_loss(self.unet(noisy, t), noise)

    def refine(self, z):
        for step in range(self.refine_steps - 1, -1, -1):
            t = torch.full((z.shape[0],), step, device=z.device, dtype=torch.long)
            z = z - self.unet(z, t)
        return z


class DiffusionFeatureHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = ConvBlock(256, 512)
        self.project = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 256))

    def forward(self, z):
        return F.normalize(self.project(self.conv(z)), dim=1)


class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(256, 256, 2, 2)
        self.cls = nn.Parameter(torch.zeros(1, 1, 256))
        self.position = nn.Parameter(torch.zeros(1, 17, 256))
        layer = nn.TransformerEncoderLayer(256, 8, 1024, dropout=.1, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 6, norm=nn.LayerNorm(256), enable_nested_tensor=False)
        nn.init.trunc_normal_(self.position, std=.02)
        nn.init.trunc_normal_(self.cls, std=.02)

    def forward(self, z):
        tokens = self.patches(z).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls.expand(z.shape[0], -1, -1), tokens], 1) + self.position
        return F.normalize(self.encoder(tokens)[:, 0], dim=1)


class RetrievalNetwork(nn.Module):
    def __init__(self, variant='full', refine_steps=4):
        super().__init__()
        self.variant = variant
        self.vae = SpatialVAE()
        self.diffusion = LatentDiffusion(refine_steps=refine_steps)
        self.local = DiffusionFeatureHead()
        self.global_branch = VisionTransformer()
        self.fusion = nn.Linear(256 if variant == 'no_transformer' else 512, 512)
        self.classifier = nn.Linear(512, 3)

    def representation(self, x, refine=True):
        if self.variant == 'no_vae':
            z = self.vae.encoder(x)
        else:
            z, _ = self.vae.encode(x)
        if refine and self.variant != 'no_diffusion':
            z = self.diffusion.refine(z)
        return z

    def forward(self, x):
        z = self.representation(x)
        a = self.local(z)
        if self.variant == 'no_transformer':
            fused = a
        else:
            b = self.global_branch(z)
            fused = torch.cat([a, b], 1)
        embedding = fused if self.variant == 'no_fusion' else self.fusion(fused)
        embedding = F.normalize(embedding, dim=1)
        return embedding, self.classifier(embedding)

    def auxiliary_losses(self, x):
        if self.variant == 'no_vae':
            z = self.vae.encoder(x)
            vae_loss = x.new_zeros(())
        else:
            reconstruction, mean, logvar, z = self.vae(x)
            vae_loss = F.mse_loss(reconstruction, x) - .5 * (1 + logvar - mean.square() - logvar.exp()).mean()
        diffusion_loss = x.new_zeros(()) if self.variant == 'no_diffusion' else self.diffusion.training_loss(z.detach())
        return vae_loss, diffusion_loss


class BaselineNetwork(nn.Module):
    def __init__(self, variant, pretrained=False):
        super().__init__()
        import timm
        options = {'in_chans': 1, 'num_classes': 0, 'pretrained': pretrained}
        if variant in {'vit_b16', 'swin_t'}:
            options['img_size'] = 128
        self.backbone = timm.create_model(BASELINES[variant], **options)
        self.project = nn.Linear(self.backbone.num_features, 512)
        self.classifier = nn.Linear(512, 3)
        self.variant = variant

    def forward(self, x):
        embedding = F.normalize(self.project(self.backbone(x)), dim=1)
        return embedding, self.classifier(embedding)


def make_model(variant, refine_steps=4, pretrained=False):
    if variant in BASELINES:
        return BaselineNetwork(variant, pretrained)
    if variant not in ABLATIONS:
        raise ValueError(variant)
    return RetrievalNetwork(variant, refine_steps)


def triplet_loss(embeddings, labels, margin):
    distances = torch.cdist(embeddings.float(), embeddings.float())
    equal = labels[:, None] == labels[None, :]
    positive = equal & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    negative = ~equal
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        return embeddings.sum() * 0
    hardest_positive = distances.masked_fill(~positive, -torch.inf).max(1).values
    hardest_negative = distances.masked_fill(~negative, torch.inf).min(1).values
    return F.relu(hardest_positive[valid] - hardest_negative[valid] + margin).mean()


def objective(embedding, logits, labels, variant, margin):
    ce = F.cross_entropy(logits, labels)
    triplet = triplet_loss(embedding, labels, margin) if variant != 'no_triplet' else embedding.sum() * 0
    return ce + .5 * triplet, ce, triplet


def epoch_pass(model, data, optimizer, aux_optimizer, device, variant, margin, train):
    model.train(train)
    totals = np.zeros(5, dtype=np.float64)
    count = 0
    for x, y in tqdm(data, leave=False, desc='Training' if train else 'Validation'):
        x, y = x.to(device), y.to(device)
        vae_loss = x.new_zeros(())
        diffusion_loss = x.new_zeros(())
        if train and aux_optimizer is not None:
            aux_optimizer.zero_grad(set_to_none=True)
            vae_loss, diffusion_loss = model.auxiliary_losses(x)
            aux = vae_loss + diffusion_loss
            if aux.requires_grad:
                aux.backward()
                torch.nn.utils.clip_grad_norm_(list(model.vae.parameters()) + list(model.diffusion.parameters()), 5)
                aux_optimizer.step()
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            embedding, logits = model(x)
            loss, ce, tri = objective(embedding, logits, y, variant, margin)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
        values = [loss, ce, tri, vae_loss, diffusion_loss]
        totals += np.array([v.detach().item() for v in values]) * len(x)
        count += len(x)
    if not count:
        raise ValueError('Empty data loader')
    return dict(zip(['loss', 'cross_entropy', 'triplet', 'vae', 'diffusion'], (totals / count).tolist()))


def train_run(args, manifest, index, seed, variant, device):
    set_seed(seed)
    train_data = loader(manifest['retrieval']['train'], index, 16, args.workers, True, seed, args.rotation)
    valid_data = loader(manifest['retrieval']['validation'], index, 16, args.workers, False, seed)
    model = make_model(variant, args.refine_steps, args.pretrained_baselines).to(device)
    output = Path(args.workdir).resolve() / 'checkpoints' / variant / f'seed_{seed}'
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    aux_optimizer = None
    if isinstance(model, RetrievalNetwork):
        aux_optimizer = torch.optim.AdamW(list(model.vae.parameters()) + list(model.diffusion.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    history = []
    settings = {'variant': variant, 'seed': seed, 'refine_steps': args.refine_steps, 'lr': args.lr, 'finetune_lr': args.finetune_lr, 'weight_decay': args.weight_decay, 'margin': args.margin, 'rotation': args.rotation, 'pretrained_baselines': args.pretrained_baselines, 'epochs': args.epochs, 'finetune_epochs': args.finetune_epochs, 'manifest_seed': manifest['seed']}
    save_json(output / 'configuration.json', settings)
    for epoch in range(args.epochs + args.finetune_epochs):
        if epoch == args.epochs:
            for group in optimizer.param_groups:
                group['lr'] = args.finetune_lr
            aux_optimizer = None
        phase = 'representation_and_retrieval' if epoch < args.epochs else 'metric_finetuning'
        train_metrics = epoch_pass(model, train_data, optimizer, aux_optimizer, device, variant, args.margin, True)
        valid_metrics = epoch_pass(model, valid_data, None, None, device, variant, args.margin, False)
        history.append({'epoch': epoch + 1, 'phase': phase, 'training': train_metrics, 'validation': valid_metrics})
        save_json(output / 'history.json', history)
        checkpoint = {'model': model.state_dict(), 'settings': settings, 'epoch': epoch + 1, 'train_ids': [r['id'] for r in manifest['retrieval']['train']], 'validation_ids': [r['id'] for r in manifest['retrieval']['validation']]}
        torch.save(checkpoint, output / 'latest.pt')
        print(f'{variant} seed={seed} epoch={epoch+1}: train={train_metrics["loss"]:.5f}, validation={valid_metrics["loss"]:.5f}', flush=True)
    torch.save(checkpoint, output / 'final.pt')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workdir', default='ultrasound_work')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--variants', nargs='+', choices=ABLATIONS + list(BASELINES), default=['full'])
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--finetune-epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--finetune-lr', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=.3)
    parser.add_argument('--rotation', type=float, default=15)
    parser.add_argument('--refine-steps', type=int, default=4)
    parser.add_argument('--pretrained-baselines', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.finetune_epochs < 0 or not 1 <= args.refine_steps <= 1000:
        parser.error('Invalid training schedule')
    work = Path(args.workdir).resolve()
    manifest = json.loads((work / 'manifest.json').read_text())
    index = json.loads((work / 'roi_index.json').read_text())
    if any(r['dataset'] == 'BUS-UCLM' for name in ['train', 'validation'] for r in manifest['retrieval'][name]):
        raise ValueError('External samples in development data')
    for variant in args.variants:
        for seed in args.seeds:
            train_run(args, manifest, index, seed, variant, torch.device(args.device))


if __name__ == '__main__':
    main()
