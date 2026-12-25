import torch, torch.nn as nn, torch.nn.functional as F, timm, open_clip

dev = "cuda" if torch.cuda.is_available() else "cpu"

# Frozen DINOv2 ViT-B/14 at 224x224 -> 16x16 patches
dino = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                         num_classes=0, img_size=224).to(dev).eval()
# Frozen CLIP ViT-B -> 512-d
clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
clip = clip.to(dev).eval()

x = torch.randn(2, 3, 224, 224, device=dev)
with torch.no_grad():
    tok = dino.forward_features(x)             # [B, 257, 768]
    cls, patches = tok[:, 0], tok[:, 1:]       # [B,768], [B,256,768]
    patches = patches.reshape(-1, 16, 16, 768).permute(0, 3, 1, 2)  # [B,768,16,16]
    goal = F.normalize(clip.encode_image(x).float(), dim=-1)        # [B,512]

spatial = nn.Sequential(nn.Conv2d(768, 128, 1), nn.ELU(),
                        nn.Conv2d(128, 32, 3, stride=2), nn.ELU(),
                        nn.Flatten()).to(dev)              # 32*7*7 = 1568
cls_head = nn.Sequential(nn.Linear(768, 64), nn.ELU()).to(dev)
act_emb = nn.Embedding(5, 32).to(dev)                      # 4 actions + "no action"

s = F.normalize(spatial(patches), dim=-1)
c = F.normalize(cls_head(cls), dim=-1)
a = act_emb(torch.zeros(2, dtype=torch.long, device=dev))
feat = torch.cat([s, c, goal, a], dim=-1)

print("patches", tuple(patches.shape), "cls", tuple(cls.shape))
print("spatial", tuple(s.shape), "cls_head", tuple(c.shape),
      "clip", tuple(goal.shape), "act", tuple(a.shape))
print("concat", tuple(feat.shape), "(expect 2176)")