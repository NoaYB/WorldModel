"""World-model imagination figure: ground-truth canvas vs open-loop imagined canvas.

RUNS ONLY IN .venvs/modeling (torch + one checkpoint forward; CPU is fine).

The IRIS / TWM / TWISTER picture for CyberWorld. One held-out episode of the
attacker the run was trained against; the model observes `warmup` steps, then
its prior is rolled forward with the TRUE defender actions and NO further
observations (`compounding_error`'s protocol, eval/rollout_metrics.py). Each
imagined latent is decoded to the 4 observable bits per host and painted through
the same exactly-invertible palette that produced the training frames
(obs/render/graph.py), so the two rows are pixel-comparable.

    PYTHONPATH=src python -m eval.wm_imagination --config ez_graph \
        --run ez_graph_BFSExfiltration_s1 --attacker BFSExfiltration

Several `--config/--run` pairs stack one imagined row per arm under the same
truth row. NEVER prints or draws an accuracy number: mismatched hosts are ringed,
nothing is scored (standing rule: return metrics only).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402
from matplotlib.patches import Circle, Patch, Rectangle           # noqa: E402

from config import schema                                         # noqa: E402
from eval.final_paper import NAME, STYLE, save                    # noqa: E402
from models.build import build_worldmodel, load_edge_index        # noqa: E402
from obs.ir import Action, Observation, ObsSchema, Role, Topology  # noqa: E402
from obs.render import graph                                      # noqa: E402

REPO = Path(__file__).resolve().parents[2]

# The attacker column -> the phase-1 run whose episodes are that attacker (osc.sh ENV[]).
RUN_ID = {"BFSServerDowntime": "p1_bfssd_perfect_late", "ServerDowntime": "p1_sd_perfect_random",
          "Exfiltration": "p1_exfil_perfect_random", "BFSExfiltration": "p1_bfsexfil_decoydet_heavy",
          "DFSImpact": "p1_dfs_perfect_random", "BruteForce": "p1_brute_perfect_random",
          "Inactive": "p1_inactive_control"}

# Same five fields as obs/adapters/cyberwheel.SCHEMA, declared here so this module
# never imports the adapter side of the pipeline.
FIELDS = ("present", "is_decoy", "isolated", "alert_now", "alert_ever")
SCHEMA = ObsSchema(fields=FIELDS, roles={"present": Role.AVAILABILITY, "isolated": Role.AVAILABILITY,
                                         "is_decoy": Role.DEFENDER_ASSET, "alert_now": Role.ACTIVITY,
                                         "alert_ever": Role.HISTORY})
TOUCH = "#FFD21E"        # column border when red touched a decoy (+100)
RING = "#D62728"         # host the model got wrong
CTX = "#2CA02C"          # context columns


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def topology(data_dir: Path) -> Topology:
    e = json.loads((data_dir / "phase1" / "edges.json").read_text())
    return Topology(nodes=tuple(e["nodes"]), zones=dict(e["zones"]),
                    edges=tuple((int(i), int(j), float(w)) for i, j, w in e["edges"]),
                    zone_order=tuple(e.get("zone_order", ())))


def paint(bits4: np.ndarray, topo: Topology, pos) -> np.ndarray:
    """`[N, 4]` (availability, asset, activity, history) -> the model's canvas."""
    b = (np.asarray(bits4) > 0).astype(np.float32)
    values = np.zeros((topo.n_nodes, len(FIELDS)), np.float32)
    values[:, 0], values[:, 1], values[:, 3], values[:, 4] = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    obs = Observation(t=0, topology=topo, schema=SCHEMA, values=values, event=None, action=Action(""))
    return graph.render(obs, graph.DEFAULT_CANVAS, positions=pos)


def episode(arrays, eid: str) -> dict[str, np.ndarray]:
    return {k: arrays[f"{eid}|{k}"] for k in ("vector", "bits", "action", "reward")}


def pick_window(arrays, meta: dict, run_id: str, warmup: int, horizon: int) -> tuple[str, int]:
    """The (episode, start) whose horizon holds a decoy touch and the most bit changes."""
    L = warmup + horizon
    best, best_key = None, (-1, -1)
    for eid in meta["episodes"]:
        if not eid.startswith(run_id + "/"):
            continue
        ep = episode(arrays, eid)
        T = ep["bits"].shape[0]
        if T < L:
            continue
        for s0 in range(0, T - L + 1):
            hz = slice(s0 + warmup, s0 + L)
            touches = int((ep["reward"][hz] >= 90).sum())
            changes = int((ep["bits"][s0 + 1:s0 + L] != ep["bits"][s0:s0 + L - 1]).any(-1).sum())
            key = (min(touches, 1), changes)
            if key > best_key:
                best, best_key = (eid, s0), key
    if best is None:
        raise SystemExit(f"no episode of {run_id} with >= {L} steps")
    return best


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def load_model(config: str, run: str, data_dir: Path, ckpt_dir: Path, device: str):
    cfg = schema.load(config, [f"run.name={run}"])
    meta = json.loads((data_dir / "phase1" / "meta.json").read_text())
    model = build_worldmodel(cfg, action_dim=len(meta["action_vocab"]),
                             edge_index=load_edge_index(data_dir, cfg.worldmodel.modalities)).to(device)
    cks = sorted((ckpt_dir / "phase1").glob(f"{run}_online_it*.pt"),
                 key=lambda p: int(re.search(r"_it(\d+)\.pt$", p.name).group(1)))
    if not cks:
        raise SystemExit(f"no checkpoint {ckpt_dir}/phase1/{run}_online_it*.pt")
    blob = torch.load(cks[-1], map_location=device)
    model.load_state_dict(blob["world_model"]["model"] if "world_model" in blob else blob["model"])
    model.eval()
    print(f"[{run}] loaded {cks[-1].name}")
    return model


@torch.no_grad()
def rollout(model, ep: dict, s0: int, warmup: int, horizon: int, device: str):
    """Posterior decodes for the context steps, prior decodes for the horizon."""
    L = warmup + horizon
    vec = torch.as_tensor(ep["vector"][s0:s0 + L], dtype=torch.float32, device=device).unsqueeze(0)
    act = torch.as_tensor(ep["action"][s0:s0 + L], dtype=torch.float32, device=device).unsqueeze(0)
    N = vec.shape[2]
    post, _ = model.observe({"vector": vec[:, :warmup]}, act[:, :warmup])
    bits, rew = [], []
    for t in range(warmup):
        d = model.decode(post[t:t + 1], N)
        bits.append(d.bits[0].cpu().numpy() > 0); rew.append(_scalar(d.reward))
    state = post[warmup - 1:warmup]
    for h in range(horizon):
        state = model.rssm.img_step(state, act[:, warmup + h])       # true action, no observation
        d = model.decode(state, N)
        bits.append(d.bits[0].cpu().numpy() > 0); rew.append(_scalar(d.reward))
    return np.stack(bits), rew


def _scalar(x):
    return None if x is None else float(x.reshape(-1)[0])


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def short_action(onehot: np.ndarray, vocab: list[str]) -> str:
    if onehot.max() <= 0:
        return "-"
    name = vocab[int(onehot.argmax())]
    verb, _, k = name.partition("#")
    verb = verb.replace("_decoy", "").replace("nothing", "wait")
    return verb if verb == "wait" else f"{verb} {k}"


def fmt_r(r) -> str:
    return "" if r is None else f"{r:+.0f}"


def draw(truth: np.ndarray, rows: list[tuple[str, np.ndarray, list]], ep: dict, s0: int,
         warmup: int, vocab: list[str], topo: Topology, pos, per_row: int, out: Path, name: str):
    """`truth [L,N,4]`; each row = (label, bits [L,N,4], predicted rewards [L])."""
    L = truth.shape[0]
    blocks = [list(range(b, min(b + per_row, L))) for b in range(0, L, per_row)]
    nr = len(rows) + 1
    plt.rcParams.update(STYLE)
    cell_w = 13.0 / per_row
    fig, axes = plt.subplots(nr * len(blocks), per_row,
                             figsize=(13, nr * len(blocks) * cell_w * 0.75 + 0.55 * len(blocks) + 0.6),
                             squeeze=False)
    for bi, cols in enumerate(blocks):
        for ci in range(per_row):
            col = cols[ci] if ci < len(cols) else None
            for ri in range(nr):
                ax = axes[bi * nr + ri, ci]
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if col is None:
                    ax.set_visible(False); continue
                t = s0 + col
                if ri == 0:
                    img, r_hat = paint(truth[col], topo, pos), None
                else:
                    label, bits, rew = rows[ri - 1]
                    img, r_hat = paint(bits[col], topo, pos), rew[col]
                ax.imshow(img, interpolation="nearest")
                if ri > 0:
                    wrong = (rows[ri - 1][1][col] != truth[col]).any(-1)
                    for i, node in enumerate(topo.nodes):
                        if wrong[i] and node in pos:
                            ax.add_patch(Circle(pos[node], 9, fill=False, ec=RING, lw=0.9))
                # borders: context (green) / decoy touched (yellow)
                r_true = float(ep["reward"][t])
                edge = CTX if col < warmup else (TOUCH if r_true >= 90 else None)
                if edge:
                    ax.add_patch(Rectangle((0, 0), img.shape[1] - 1, img.shape[0] - 1, fill=False,
                                           ec=edge, lw=1.8, zorder=5))
                if ri == 0:
                    hdr = f"t={t}  {short_action(ep['action'][t], vocab)}\n$r$={fmt_r(r_true)}"
                    ax.set_title(hdr, fontsize=7.5, pad=2)
                else:
                    ax.text(0.5, -0.06, f"$\\hat r$={fmt_r(r_hat)}", transform=ax.transAxes,
                            ha="center", va="top", fontsize=7.5, color="#333333")
                if ci == 0:
                    ax.set_ylabel("ground truth" if ri == 0 else rows[ri - 1][0], fontsize=8.5)
    pal = graph.PALETTE
    def sw(k): return np.array(pal[k]) / 255.0
    handles = [Patch(fc=sw((1, 0, 0, 0)), label="host, quiet"), Patch(fc=sw((1, 0, 0, 1)), label="host, alerted earlier"),
               Patch(fc=sw((1, 0, 1, 0)), label="host, alerting now"),
               Patch(fc=sw((1, 0, 1, 1)), label="host, alerting now + earlier"),
               Patch(fc=sw((1, 1, 0, 0)), label="decoy, quiet"),
               Patch(fc=sw((1, 1, 1, 0)), label="decoy touched by red"),
               Line2D([], [], color=RING, marker="o", mfc="none", ls="", ms=8, label="host predicted wrongly"),
               Patch(fc="none", ec=CTX, lw=1.8, label="context (observed)"),
               Patch(fc="none", ec=TOUCH, lw=1.8, label="decoy touched, $r=+100$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=8, frameon=False)
    save(fig, out / name)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", nargs="+", default=["ez_graph"])
    ap.add_argument("--run", nargs="+", default=["ez_graph_BFSExfiltration_s1"])
    ap.add_argument("--label", nargs="*", default=None, help="row labels (default: CyberWorld (<arm>))")
    ap.add_argument("--attacker", default="BFSExfiltration")
    ap.add_argument("--episode", default=None, help="episode id (default: auto-pick)")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--per-row", type=int, default=8)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    ap.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parents[2] / "checkpoints")
    ap.add_argument("--out", type=Path, default=REPO / "results/FINAL/paper")
    ap.add_argument("--name", default="P7_wm_imagination")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if len(a.config) != len(a.run):
        raise SystemExit("--config and --run must have the same length")

    meta = json.loads((a.data_dir / "phase1" / "meta.json").read_text())
    arrays = np.load(a.data_dir / "phase1" / "arrays.npz")
    topo = topology(a.data_dir); pos = graph.layout(topo)
    if a.episode is None:
        eid, s0 = pick_window(arrays, meta, RUN_ID[a.attacker], a.warmup, a.horizon)
    else:
        eid, s0 = a.episode, a.start or 0
    ep = episode(arrays, eid)
    L = a.warmup + a.horizon
    truth = ep["bits"][s0:s0 + L] > 0
    # round trip of the painter (the canvas is exactly invertible by construction)
    assert np.array_equal(graph.decode(paint(truth[0], topo, pos), topo, positions=pos) > 0, truth[0])
    print(f"episode {eid}  steps {s0}..{s0 + L - 1}  decoy touches in horizon: "
          f"{int((ep['reward'][s0 + a.warmup:s0 + L] >= 90).sum())}")

    rows = []
    for k, (cfg_name, run) in enumerate(zip(a.config, a.run)):
        model = load_model(cfg_name, run, a.data_dir, a.ckpt_dir, a.device)
        bits, rew = rollout(model, ep, s0, a.warmup, a.horizon, a.device)
        arm = cfg_name.split("_", 1)[-1]
        label = (a.label[k] if a.label and k < len(a.label) else NAME.get(arm, cfg_name))
        rows.append((label, bits, rew))
        # sanity, printed only: the posterior should reproduce what it just observed
        agree = int((bits[:a.warmup] == truth[:a.warmup]).all(-1).sum())
        print(f"[{run}] context hosts reproduced by the posterior: {agree}/{a.warmup * truth.shape[1]}")
        del model
    draw(truth, rows, ep, s0, a.warmup, meta["action_vocab"], topo, pos, a.per_row, a.out, a.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
