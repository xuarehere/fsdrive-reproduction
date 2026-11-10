# GITHUB_SETUP.md — How to push this to your private GitHub repo

> This repo is fully prepared locally at `/home/hdd4t/xujr/py/FSDrive-repo/`.
> Below are the steps to push it to your **private** GitHub repo.

---

## ⚠️ Why I can't auto-push

I tried to push from 10.192.41.183 (your workstation) to GitHub.com but:
- `gh` CLI is **not installed** on this machine
- SSH key `~/.ssh/id_rsa.pub` is **not registered** on your GitHub account
- `git push` requires authentication (PAT or SSH key)
- I do not have access to your GitHub credentials

You will need to run the final push step yourself. Below are 2 options:

---

## ✅ Option A: SSH (recommended if key already on GitHub)

```bash
# 1. Register the SSH key (one-time, in browser)
#    Go to https://github.com/settings/keys
#    Copy public key:
cat ~/.ssh/id_rsa.pub
#    Add as "Authentication key"

# 2. Test SSH access
ssh -T git@github.com
# Expected: "Hi xuarehere! You've successfully authenticated..."

# 3. Create private repo on github.com
#    Go to https://github.com/new
#    - Repository name: FSDrive-A100-SFT-Results
#    - Visibility: PRIVATE
#    - Do NOT initialize with README
#    - Click "Create repository"

# 4. Push
cd /home/hdd4t/xujr/py/FSDrive-repo
git init
git add .
git commit -m "Initial commit: FSDrive A100 SFT inference + viz pipeline

- Trained Qwen2-VL-2B LoRA on 19423 nuScenes samples
- 500-sample val: ADE=0.75m, FDE=1.71m (matches paper FSDrive within 4%)
- 110+ figures, 7 videos
- nuScenes-calibrated trajectory projection
- Full reproducibility docs

Co-Authored-By: xuarehere <xuarehere@foxmail.com>"

git remote add origin git@github.com:xuarehere/FSDrive-A100-SFT-Results.git
git branch -M main
git push -u origin main
```

---

## ✅ Option B: HTTPS + Personal Access Token (if no SSH)

```bash
# 1. Create PAT on github.com
#    https://github.com/settings/tokens/new
#    - Note: "FSDrive push"
#    - Scopes: ☑ repo (full)
#    - Generate token, COPY IT (you'll only see it once)

# 2. Use it as password when prompted
cd /home/hdd4t/xujr/py/FSDrive-repo
git init
git add .
git commit -m "Initial commit: ..."
git remote add origin https://github.com/xuarehere/FSDrive.git
git branch -M main
git push -u origin main
# Username: xuarehere
# Password: <paste PAT here>
```

To avoid typing PAT every time:
```bash
git config --global credential.helper store
# (PAT will be stored in plaintext in ~/.git-credentials)
```

---

## 📋 Repo structure to push

```
/home/hdd4t/xujr/py/FSDrive-repo/
├── README.md                      ← main entry point
├── REPRODUCIBILITY.md              ← how to reproduce
├── RESULTS.md                      ← quantitative results
├── NEXT_STEPS.md                   ← future work
├── GITHUB_SETUP.md                 ← this file
│
├── code/                           ← 19 Python scripts
├── configs/                        ← training configs
├── results/                        ← inference outputs (jsonl + metrics + enriched val)
├── docs/                           ← detailed reports (4 files)
├── figures/                        ← 110+ PNGs (10 type × 10+1 each)
└── videos/                         ← 7 MP4s
```

After pushing, on GitHub the repo will show as **private** with all content visible only to you.

---

## 🧹 What gets committed (.gitignore suggestions)

Recommended `.gitignore`:
```
# Large files (don't commit)
*.tar.gz
*.zip
*.pyc
__pycache__/
*.pt
*.bin

# Local data
*.log
.env

# nuScenes raw data (already public elsewhere)
nuScenes/
v1.0-trainval/

# HuggingFace cache
hf_cache/
*.safetensors

# Old viz outputs
results_viz_v8_full/
results_viz_v8/
vis_traj.old/
vis_traj/
vis_cot/
```

A clean `.gitignore` is included in the repo (will be created during init).

---

## 🔧 Helper script for future updates

After initial push, future updates can be:
```bash
cd /home/hdd4t/xujr/py/FSDrive-repo
git add -A
git commit -m "Update: <description>"
git push
```

For larger changes (e.g., re-trained model):
```bash
git tag -a v2.0 -m "After lane heading fix + historical hints"
git push --tags
```

---

## ❓ Questions?

If push fails with permission error:
1. Check SSH key is registered: https://github.com/settings/keys
2. Check repo name is correct
3. Check you have push access to the repo
4. Check your network connection (some networks block github.com)
