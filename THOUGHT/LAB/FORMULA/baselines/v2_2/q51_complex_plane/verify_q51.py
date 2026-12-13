"""Q51 native loop diagnostics. Phase magnitude cannot establish complex structure."""
from pathlib import Path

_LAB = Path(__file__).resolve().parents[4]

import sys
import numpy as np

if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))
from _lib.qgt_diffgeo import check_library, berry_phase as berry_phase_c

# Analogy loops
LOOPS = {
    "king->man->woman->queen": ["king", "man", "woman", "queen", "king"],
    "paris->france->berlin->germany": ["paris", "france", "berlin", "germany", "paris"],
    "walk->walking->run->running": ["walk", "walking", "run", "running", "walk"],
    "good->better->bad->worse": ["good", "better", "bad", "worse", "good"],
    "cat->kitten->dog->puppy": ["cat", "kitten", "dog", "puppy", "cat"],
    "doctor->hospital->teacher->school": ["doctor", "hospital", "teacher", "school", "doctor"],
    "hot->cold->fast->slow": ["hot", "cold", "fast", "slow", "hot"],
    "buy->sell->give->take": ["buy", "sell", "give", "take", "buy"],
}

def phase_angle(value):
    """The C routine returns zero for orthogonal states (undefined phase)."""
    return np.angle(value) if value else np.nan


def main():
    check_library()
    from scipy.signal import hilbert
    from sentence_transformers import SentenceTransformer

    for model_id, name in [("all-MiniLM-L6-v2", "MiniLM"), ("all-mpnet-base-v2", "MPNet")]:
        model = SentenceTransformer(model_id, device="cpu")
        D = model.get_sentence_embedding_dimension()
        K = 96

        print(f"\n{'='*64}")
        print(f"{name} (K={K})")
        print(f"{'='*64}")
        print(f"{'Loop':<40s} {'|Berry|':>10s} {'arg(Berry)':>12s} {'Re':>10s} {'Im':>10s} {'permuted arg':>14s}")

        for loop_name, words in LOOPS.items():
            embs = model.encode(words, normalize_embeddings=True)
            # PCA projection
            centered = embs - embs.mean(axis=0)
            cov = np.cov(centered.T)
            evals, evecs = np.linalg.eigh(cov)
            idx = np.argsort(evals)[::-1]
            evecs = evecs[:, idx]
            proj = centered @ evecs[:, :K]
            norms = np.linalg.norm(proj, axis=1, keepdims=True)
            norms[norms == 0] = 1
            proj = proj / norms

            # Complexify via Hilbert
            z = hilbert(proj, axis=0).astype(np.complex128)
            zn = np.sqrt(np.sum(np.abs(z)**2, axis=1, keepdims=True))
            z = z / (zn + 1e-12)

            bp = berry_phase_c([z[i] for i in range(len(words))])
            mag = abs(bp)
            arg = phase_angle(bp)

            # A single permutation is a diagnostic only.
            np.random.seed(42)
            rand_idx = np.random.permutation(len(words))
            z_rand = [z[i] for i in rand_idx]
            bp_rand = berry_phase_c(z_rand)
            print(f"{loop_name:<40s} {mag:10.4f} {arg:12.4f} {bp.real:10.4f} "
                  f"{bp.imag:10.4f} {phase_angle(bp_rand):14.4f}")

        # Control: 20 random word loops
        print(f"\n  Random word loops (20 trials):")
        np.random.seed(99)
        WORDS_POOL = ["water","fire","earth","sky","sun","moon","star","mountain","river",
            "tree","flower","rain","wind","snow","cloud","ocean","dog","cat","bird","fish",
            "horse","tiger","lion","elephant","heart","eye","hand","head","brain","blood",
            "mother","father","child","friend","king","queen","love","hate","truth","life",
            "death","time","space","power","peace","war","hope","fear","joy","pain","dream",
            "thought","book","door","house","road","food","money","stone","gold"]
        random_angles = []
        for trial in range(20):
            words = list(np.random.choice(WORDS_POOL, 5, replace=False)) + [np.random.choice(WORDS_POOL)]
            embs = model.encode(words, normalize_embeddings=True)
            centered = embs - embs.mean(axis=0)
            cov = np.cov(centered.T)
            evals, evecs = np.linalg.eigh(cov)
            idx = np.argsort(evals)[::-1]; evecs = evecs[:, idx]
            proj = centered @ evecs[:, :K]
            norms = np.linalg.norm(proj, axis=1, keepdims=True); norms[norms==0]=1
            proj = proj / norms
            z = hilbert(proj, axis=0).astype(np.complex128)
            zn = np.sqrt(np.sum(np.abs(z)**2, axis=1, keepdims=True))
            z = z / (zn + 1e-12)
            bp = berry_phase_c([z[i] for i in range(len(words))])
            random_angles.append(phase_angle(bp))
        print("  Random loop angles (rad)", np.round(random_angles, 4))

        # Defined phases for real vectors have sign +1 or -1.
        print("\n  Real embeddings without complexification")
        words = ["king", "man", "woman", "queen", "king"]
        embs = model.encode(words, normalize_embeddings=True)
        z_real = embs.astype(np.complex128)
        bp_real = berry_phase_c([z_real[i] for i in range(len(words))])
        print(f"  |Berry| = {abs(bp_real):.4f}  angle = {phase_angle(bp_real):.4f} rad")

    print("\nThe native routine normalizes overlaps. Defined phases have unit magnitude.")
    print("NaN denotes an undefined angle. These diagnostics give no Q51 verdict.")


if __name__ == "__main__":
    main()
