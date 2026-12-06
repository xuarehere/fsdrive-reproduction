#!/usr/bin/env python3
"""Build train_p4_grounded.json with dynamic speed drop (35% strip, 15% drop)."""
import json, re, random, sys, os

def strip_hints(val_text):
    val_text = re.sub(r"(Current speed:\s*)[-\d.]+", r"\g<1>0.00", val_text)
    val_text = re.sub(r"(vx=)[-\d.]+", r"\g<1>0.00", val_text)
    val_text = re.sub(r"(vy=)[-\d.]+", r"\g<1>0.00", val_text)
    val_text = re.sub(r"(yaw_rate=)[-\d.]+", r"\g<1>0.00", val_text)
    return val_text

def drop_hints(val_text):
    val_text = re.sub(r"^Current speed:.*$\n?", "", val_text, flags=re.M)
    val_text = re.sub(r"^Vehicle:.*$\n?", "", val_text, flags=re.M)
    return val_text

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "LLaMA-Factory/data/train_cot_motion.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "LLaMA-Factory/data/train_p4_grounded.json"
    
    if not os.path.exists(src):
        src_alt = "data/train_cot_motion.json"
        if os.path.exists(src_alt):
            src = src_alt
    print(f"Reading from {src}...")
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    random.seed(42)
    n_strip, n_drop, n_orig = 0, 0, 0
    
    for item in data:
        r = random.random()
        convs = item.get("conversations", [])
        if not convs:
            continue
        user_val = convs[0].get("value", "")
        
        if r < 0.35:
            # 35% strip hints (set to 0.00)
            convs[0]["value"] = strip_hints(user_val)
            n_strip += 1
        elif r < 0.50:
            # 15% drop hints completely (unseen format)
            convs[0]["value"] = drop_hints(user_val)
            n_drop += 1
        else:
            n_orig += 1
            
    print(f"Processed {len(data)} samples:")
    print(f"  - Original with hints: {n_orig} ({n_orig/len(data)*100:.1f}%)")
    print(f"  - Strip hints (0.00):  {n_strip} ({n_strip/len(data)*100:.1f}%)")
    print(f"  - Drop hints (no spd): {n_drop} ({n_drop/len(data)*100:.1f}%)")
    
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved to {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")

if __name__ == "__main__":
    main()
