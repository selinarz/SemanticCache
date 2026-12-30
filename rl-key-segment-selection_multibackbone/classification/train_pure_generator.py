"""DistilBART-only Classification REINFORCE, no selector or SFT."""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from generation_augmented_selector import SummaryPolicy
from semantic_reward import add_semantic_switch, semantic_penalty, semantic_similarity
from model import FrozenSegmentEncoder, SigmoidCalibrator


def repeat(text):
    words = re.findall(r"\w+", text.casefold())
    grams = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.


def reviewed_inputs(folder):
    from pair_data import read_split
    training, edges = read_split(folder, "train")
    validation, validation_edges = read_split(folder, "validation")
    if training.keys() & validation.keys():
        raise ValueError("Overlapping train and validation states")
    probability = float((folder.parent / "hard_negative_probability.txt").read_text())
    if not 0 <= probability <= 1:
        raise ValueError("Invalid hard negative probability")
    choices = defaultdict(lambda: [[], [], []])
    for (target, candidate), (label, difficult) in edges.items():
        choices[target][label].append(candidate)
        if difficult:
            choices[target][2].append(candidate)
    anchors = sorted(key for key, (negatives, positives, _) in choices.items() if positives and negatives)
    if len(anchors) != len(training) or not validation_edges:
        raise ValueError("Expected both labels for every TM3 anchor and nonempty validation pairs")
    val = [dict(prompt_a=validation[left]["prompt"], prompt_b=validation[right]["prompt"], correct=label)
           for (left,right),(label,_) in validation_edges.items()]
    print("Reviewed pairs", len(edges), "hard probability", probability, "validation pairs", len(val))
    return {key:row["prompt"] for key,row in training.items()}, anchors, choices, probability, val


def draw_reviewed(key, choices, probability, rng):
    negatives, positives, difficult = choices[key]
    use_hard = bool(difficult) and rng.random() < probability
    return rng.choice(positives), rng.choice(difficult if use_hard else negatives), use_hard


def main():
    parser = argparse.ArgumentParser()
    for key in ("data", "output", "generator", "embedding"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--reviewed-pairs", action="store_true")
    parser.add_argument("--check-pairs", action="store_true")
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--anchors-per-batch", type=int, choices=(1, 2, 4), default=4)
    add_semantic_switch(parser)
    args = parser.parse_args()
    if args.check_pairs and not args.reviewed_pairs:
        parser.error("--check-pairs requires --reviewed-pairs")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    rng = random.Random(42)
    torch.manual_seed(42)
    device = torch.device("cuda")
    if args.reviewed_pairs:
        texts, anchors, choices, probability, val = reviewed_inputs(args.data)
        keys = list(texts)
    else:
        groups = defaultdict(list)
        texts, ids = {}, {}
        for line in (args.data / "train_segments.jsonl").open():
            row = json.loads(line)
            key = str(row["pair_index"])
            texts[key], ids[key] = row["prompt"], str(row["ID_Set"])
            groups[ids[key]].append(key)
        pool = json.loads((args.data / "train_hard_negative_pools.json").read_text())
        keys = list(texts)
        hard = {k: [str(i) for i in pool[k] if str(i) in ids and ids[str(i)] != ids[k]] for k in keys}
        anchors = sorted(k for k in keys if hard[k] and any(texts[i] != texts[k] for i in groups[ids[k]]))
        val = [json.loads(line) for line in (args.data / "validation_pairs_unique.jsonl").open()]
    prompts = list(dict.fromkeys(r["prompt_"+s] for r in val for s in "ab"))
    print("train, anchors, val prompts, pairs", len(keys), len(anchors), len(prompts), len(val))
    if args.check_pairs:
        for key in anchors:
            positive, negative, _ = draw_reviewed(key, choices, probability, rng)
            if positive not in choices[key][1] or negative not in choices[key][0]:
                raise ValueError("Invalid reviewed pair")
        print("Sampling check passed")
        return
    policy = SummaryPolicy(str(args.generator), 32).to(device)
    ref = SummaryPolicy(str(args.generator), 32).model.requires_grad_(False).eval().to(device)
    encoder = FrozenSegmentEncoder(str(args.embedding)).to(device)
    cal = SigmoidCalibrator().to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-6)
    cal_opt = torch.optim.Adam(cal.parameters(), lr=1e-5)
    best, start, baseline = -float("inf"), 1, None
    if (out / "last.ckpt").exists():
        state = torch.load(out / "last.ckpt", map_location="cpu", weights_only=False)
        for name, obj in [('generator',policy.model),('calibrator',cal),('optimizer',opt),('cal_optimizer',cal_opt)]:
            obj.load_state_dict(state[name])
        rng.setstate(state["random"])
        torch.cuda.set_rng_state(state["cuda"])
        start, best, baseline = state["epoch"]+1, state["best"], state["baseline"]
        del state
    elif args.warm_start:
        state = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        policy.model.load_state_dict(state["generator"])
        cal.load_state_dict(state["calibrator"])
        start = state["epoch"] + 1
        best = -float("inf")
        print(f"Loaded Generator weights, starting epoch {start} with fresh optimizers")
        del state

    @torch.no_grad()
    def validate(epoch):
        summaries = {}
        validation_batch_size = 2 * args.anchors_per_batch
        for i in range(0, len(prompts), validation_batch_size):
            batch = prompts[i:i+validation_batch_size]
            summaries.update(zip(batch, policy(batch, sample=False)[0]))
        vec = torch.cat([encoder.encode_flat([summaries[p] for p in prompts[i:i+32]], device)
                         for i in range(0, len(prompts), 32)])
        index = dict(zip(prompts, vec))
        a,b = [torch.stack([index[r["prompt_"+s]] for r in val]) for s in "ab"]
        logits = cal((a*b).sum(-1))
        y = logits.new_tensor([float(r["correct"]) for r in val])
        reward = -F.binary_cross_entropy_with_logits(logits,y).item()
        with (out / "validation_samples.jsonl").open("a") as f:
            for p in prompts[:10]:
                print(json.dumps(dict(epoch=epoch,prompt=p,summary=summaries[p])), file=f)
        return reward, ((logits>=0)==y.bool()).float().mean().item(), len(set(summaries.values()))

    def save(name, state):
        path = out / (name+".partial")
        torch.save(state,path)
        path.replace(out / (name+".ckpt"))

    anchors_per_batch = args.anchors_per_batch
    batches_per_epoch = 1000 // anchors_per_batch
    accumulation_steps = 16 // anchors_per_batch
    for epoch in range(start,2001):
        nhard = 0
        for step in range(batches_per_epoch):
            batch = []
            for a in rng.choices(anchors,k=anchors_per_batch):
                if args.reviewed_pairs:
                    positive, negative, use_hard = draw_reviewed(a, choices, probability, rng)
                    nhard += use_hard
                    batch.extend([texts[a],texts[positive],texts[negative]])
                    continue
                p = rng.choice(groups[ids[a]])
                while texts[p] == texts[a]:
                    p = rng.choice(groups[ids[a]])
                use_hard = rng.random()<.5
                nhard += use_hard
                n = rng.choice(hard[a] if use_hard else keys)
                while ids[n]==ids[a]:
                    n = rng.choice(keys)
                batch.extend([texts[a],texts[p],texts[n]])
            if step % accumulation_steps == 0:
                opt.zero_grad(set_to_none=True)
                cal_opt.zero_grad(set_to_none=True)
            z, logp, kl = policy.rollout(batch,sample=True,reference=ref)
            v = encoder.encode_flat(z,device).reshape(anchors_per_batch,3,-1)
            logits = cal((v[:,:1]*v[:,1:]).sum(-1))
            bce = F.binary_cross_entropy_with_logits(logits, logits.new_tensor([[1.,0.]]*anchors_per_batch), reduction="none")
            rep = logits.new_tensor([repeat(t) for t in z]).reshape(anchors_per_batch,3)
            rewards = -bce.detach() - .1*(rep[:,:1]+rep[:,1:])/2
            if args.semantic_reward:
                # Each anchor contributes to both the positive and negative pair.
                similarity = semantic_similarity(encoder, batch[::3], z[::3], device)
                rewards = rewards - semantic_penalty(similarity[:, None])
            ll = logp.reshape(anchors_per_batch,3)
            advantage = rewards - (baseline if baseline is not None else 0.)
            loss = -(advantage*(ll[:,:1]+ll[:,1:])).mean()+.02*kl+bce.mean()
            group_start = step - step % accumulation_steps
            group_size = min(accumulation_steps, batches_per_epoch - group_start)
            (loss/group_size).backward()
            current = rewards.mean().item()
            baseline = current if baseline is None else .95*baseline+.05*current
            if step - group_start + 1 == group_size:
                torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                cal_opt.step()
                if step == accumulation_steps - 1 or (step+1) % (5*accumulation_steps) == 0 or step == batches_per_epoch - 1:
                    print(f"epoch={epoch} batch={step+1}/{batches_per_epoch} hard={nhard} bce={bce.mean().item():.5f} kl={kl.item():.5f} sample={z[0]!r}")
        reward, accuracy, unique = validate(epoch)
        metrics = dict(epoch=epoch,validation_reward=reward,accuracy=accuracy,unique=unique,hard=nhard)
        print(metrics)
        with (out/"metrics.jsonl").open("a") as f:
            print(json.dumps(metrics),file=f)
        state = dict(epoch=epoch,generator=policy.model.state_dict(),calibrator=cal.state_dict(),config=vars(args))
        if reward>best:
            best = reward
            save("best",state)
        if epoch % 500 == 0: save(f"epoch_{epoch}",state)
        save("last",dict(state,optimizer=opt.state_dict(),cal_optimizer=cal_opt.state_dict(),
                         best=best,baseline=baseline,random=rng.getstate(),cuda=torch.cuda.get_rng_state()))


if __name__ == "__main__":
    main()
