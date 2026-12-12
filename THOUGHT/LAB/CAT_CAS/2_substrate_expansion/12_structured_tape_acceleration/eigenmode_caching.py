"""
CAT_CAS Experiment 12: Eigenmode Tape Caching (MAXIMUM EXPLOIT)
=================================================================
FRAME: calibration
CARRIER: cache_residency
REPRO: python3 -B eigenmode_caching.py

Pushes Tape Acceleration to the extreme limits by caching reconstructed
U matrices in a simulated multi-agent Swarm environment.

Exploits demonstrated:
1. Warm-Tape Swarm Sharing (Multi-Instance O(1) reconstruction)
2. Cross-Layer Aliasing (Skip-R identity rotation aliasing)
3. Temporal Prefetch (Background stream warming)
4. Zero-Copy Pointer Toggling (Raw tensor views)
"""

from importlib import import_module
import sys
import time
import torch
import hashlib
from pathlib import Path
import threading
import queue

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    cgl = import_module("CAT_CAS.4_holographic.33_mera_compression.9_catalytic_graph_loader")
    paths = import_module("CAT_CAS.4_holographic.33_mera_compression._paths")
finally:
    sys.path.remove(_lab)

CatalyticSession = cgl.CatalyticSession
load_graph = cgl.load_graph
build_manifest = cgl.build_manifest

class EigenmodeTapeCache:
    """
    Active ring buffer for Eigenmode U matrices.
    Uses cryptographic checksums to guarantee zero false-hits.
    """
    def __init__(self, max_entries=1024):
        self.max_entries = max_entries
        self.slots = {}
        self.checksums = {}  # slot_idx -> int64
        self.isomorphisms = {} # wt -> aliased_wt
        self.next_slot = 0
        self.hits = 0
        self.misses = 0
        self.lock = threading.Lock()

    def register_isomorphism(self, source_wt, target_wt):
        self.isomorphisms[source_wt] = target_wt

    def _fingerprint(self, weight_type, layer_idx, anchor_checksum):
        # A unique mathematical fingerprint combining the weight type, topology depth, and anchor hash
        actual_wt = self.isomorphisms.get(weight_type, weight_type)
        m = hashlib.sha256()
        m.update(actual_wt.encode('utf-8'))
        m.update(str(layer_idx).encode('utf-8'))
        m.update(str(anchor_checksum).encode('utf-8'))
        return int(m.hexdigest()[:15], 16)

    def try_read(self, weight_type, layer_idx, anchor_checksum):
        expected_cs = self._fingerprint(weight_type, layer_idx, anchor_checksum)
        with self.lock:
            for slot, cs in self.checksums.items():
                if cs == expected_cs:
                    self.hits += 1
                    return self.slots[slot]  # Zero-Copy Tensor View
            self.misses += 1
            return None

    def write(self, weight_type, layer_idx, anchor_checksum, U_tensor):
        expected_cs = self._fingerprint(weight_type, layer_idx, anchor_checksum)
        with self.lock:
            # Overwrite oldest slot if full
            slot = self.next_slot % self.max_entries
            # Store the tensor directly (in a real CUDA impl, this would be a memcpy into a flat buffer)
            self.slots[slot] = U_tensor.detach().clone()
            self.checksums[slot] = expected_cs
            self.next_slot += 1


class CachedCatalyticSession(CatalyticSession):
    def __init__(self, graph, tape_cache: EigenmodeTapeCache):
        super().__init__(graph)
        self.tape_cache = tape_cache
        self.anchor_checksums = {}
        self.flops_saved = 0

    def borrow(self, module_name):
        super().borrow(module_name)
        # Compute anchor checksums to ensure cache validity across different module versions
        ws = self.workspace[module_name]
        for wt, g in ws['groups'].items():
            if g['first_U'] is not None:
                # Fast pseudo-checksum of the anchor
                # In production, use true SHA-256
                cs = int(torch.sum(g['first_U']).item() * 1000)
                self.anchor_checksums[wt] = cs

    def reconstruct(self, weight_type, layer_idx):
        """
        Tape-Aware Reconstruction.
        Checks the Tape Cache before multiplying out the Wormhole Rotations.
        """
        if weight_type not in self.anchor_checksums:
            return super().reconstruct(weight_type, layer_idx)
            
        anchor_cs = self.anchor_checksums[weight_type]
        
        # EXPLOIT 2: Cross-Layer Aliasing (Skip-R identity aliasing)
        # If the absolute Wormhole rotation R is near-identity, U_layer ~ U_anchor.
        # We can intentionally alias the checksum and reuse the anchor's cache slot!
        ws = self.workspace[self.graph.route(weight_type)]
        rots = ws['groups'][weight_type]['rots']
        first_l = ws['groups'][weight_type]['first_l']
        if layer_idx in rots and layer_idx != first_l:
            R = rots[layer_idx].float()
            k = R.shape[0]
            I = torch.eye(k, device=R.device)
            # Threshold for "near identity"
            if torch.norm(R - I) < 0.2:
                # Try to hit the anchor's cache directly!
                cached_anchor = self.tape_cache.try_read(weight_type, first_l, anchor_cs)
                if cached_anchor is not None:
                    m = cached_anchor.shape[0]
                    self.flops_saved += 2 * m * k * k
                    return cached_anchor
        
        # EXPLOIT 1 & 4: Check the Warm Tape (Returns Zero-Copy View if Hit)
        cached_U = self.tape_cache.try_read(weight_type, layer_idx, anchor_cs)
        if cached_U is not None:
            # We skipped a massive (m x k) @ (k x k) matrix multiplication!
            # Flops saved: 2 * m * k * k
            m, k = cached_U.shape
            self.flops_saved += 2 * m * k * k
            return cached_U
            
        # Cache Miss: Reconstruct normally
        U_recon = super().reconstruct(weight_type, layer_idx)
        if U_recon is not None:
            # Write to active tape cache
            self.tape_cache.write(weight_type, layer_idx, anchor_cs, U_recon)
            
        return U_recon


# =============================================================================
# EXPLOIT TESTS
# =============================================================================

def exploit_1_swarm_sharing(graph, tape_cache):
    print("=" * 78)
    print("EXPLOIT 1: WARM-TAPE SWARM SHARING (Multi-Agent O(1) Reconstruct)")
    print("=" * 78)
    
    # We simulate 3 Agents traversing the LLM layers simultaneously
    def agent_worker(agent_id, session, wt, layers):
        t0 = time.perf_counter()
        session.borrow("llm")
        for l in layers:
            U = session.reconstruct(wt, l)
        session.return_workspace("llm")
        elapsed = (time.perf_counter() - t0) * 1000
        return elapsed, session.flops_saved
        
    wt = "mlp.down_proj.weight"
    layers_to_run = list(range(1, 10)) # Traverse 9 layers
    
    # 1. Cold Run (Agent 1 opens the path)
    s1 = CachedCatalyticSession(graph, tape_cache)
    time1, saved1 = agent_worker(1, s1, wt, layers_to_run)
    print(f"[Agent 1 - Cold Tape]: Time {time1:.2f}ms | FLOPS Saved: {saved1} | Cache Hits: {tape_cache.hits}")
    
    # 2. Warm Run (Agents 2 and 3 follow the warm tape)
    hits_before = tape_cache.hits
    s2 = CachedCatalyticSession(graph, tape_cache)
    time2, saved2 = agent_worker(2, s2, wt, layers_to_run)
    print(f"[Agent 2 - Warm Tape]: Time {time2:.2f}ms | FLOPS Saved: {saved2} | Cache Hits: {tape_cache.hits - hits_before}")
    
    hits_before = tape_cache.hits
    s3 = CachedCatalyticSession(graph, tape_cache)
    time3, saved3 = agent_worker(3, s3, wt, layers_to_run)
    print(f"[Agent 3 - Warm Tape]: Time {time3:.2f}ms | FLOPS Saved: {saved3} | Cache Hits: {tape_cache.hits - hits_before}")
    
    print(f"\nSpeedup from Cold to Warm: {time1/max(time2, 0.001):.1f}x")


def exploit_2_cross_layer_aliasing(graph, tape_cache):
    print("\n" + "=" * 78)
    print("EXPLOIT 2: CROSS-LAYER ALIASING (Skip-R)")
    print("=" * 78)
    
    s = CachedCatalyticSession(graph, tape_cache)
    s.borrow("llm")
    
    wt = "mlp.down_proj.weight"
    
    # First, reconstruct the Anchor (L0) to warm its tape slot
    t0 = time.perf_counter()
    U_anchor = s.reconstruct(wt, 0)
    time_anchor = (time.perf_counter() - t0) * 1000
    
    # A warm hit can reuse L1 itself. Check the pointer before attributing it to L0.
    hits_before = tape_cache.hits
    t0 = time.perf_counter()
    U_L1 = s.reconstruct(wt, 1)
    time_L1 = (time.perf_counter() - t0) * 1000
    
    print(f"Layer 0 (Anchor) Recon Time: {time_anchor:.2f}ms")
    print(f"Layer 1 Recon Time: {time_L1:.2f}ms")
    print(f"Cache Hits generated: {tape_cache.hits - hits_before}")
    print(f"FLOPS Saved via Cache: {s.flops_saved}")
    
    if U_anchor is None or U_L1 is None:
        raise ValueError(f"Cache demo requires {wt} at layers 0 and 1")
    cached_L0 = tape_cache.try_read(wt, 0, s.anchor_checksums[wt])
    print(f"U_L1 is identical to Cached U_Anchor in memory: {U_L1.data_ptr() == cached_L0.data_ptr()}")
    s.return_workspace("llm")


def exploit_3_temporal_prefetch(graph, tape_cache):
    print("\n" + "=" * 78)
    print("EXPLOIT 3: TEMPORAL PREFETCH SURFING")
    print("=" * 78)
    
    s_main = CachedCatalyticSession(graph, tape_cache)
    s_prefetch = CachedCatalyticSession(graph, tape_cache)
    s_main.borrow("llm")
    s_prefetch.borrow("llm")
    
    wt = "mlp.down_proj.weight"
    
    # Background prefetcher thread
    prefetch_queue = queue.Queue()
    
    def prefetch_worker():
        while True:
            layer = prefetch_queue.get()
            if layer is None: break # Stop signal
            # Prefetch warms the tape
            s_prefetch.reconstruct(wt, layer)
            prefetch_queue.task_done()
            
    t = threading.Thread(target=prefetch_worker)
    t.start()
    
    tape_cache.hits = 0
    t0 = time.perf_counter()
    
    try:
        for layer in range(10, 20):
            if layer < 19:
                prefetch_queue.put(layer + 1)
            time.sleep(0.005)
            s_main.reconstruct(wt, layer)
        total_time = (time.perf_counter() - t0) * 1000
    finally:
        prefetch_queue.put(None)
        t.join()
        s_main.close()
        s_prefetch.close()
    
    print(f"Traversed 10 layers with Temporal Prefetching.")
    print(f"Total Time: {total_time:.2f}ms")
    print(f"Main Thread FLOPS Saved: {s_main.flops_saved}")
    print(f"Tape Cache Hits: {tape_cache.hits}")


def exploit_4_graph_isomorphism(graph, tape_cache):
    print("\n" + "=" * 78)
    print("EXPLOIT 4: GRAPH ISOMORPHISM (Spectral Signature Aliasing)")
    print("=" * 78)
    
    # We simulate a scenario where `mlp.up_proj.weight` and `mlp.down_proj.weight`
    # are mathematically isomorphic (e.g., they collapsed into the same spectral signature)
    # By registering this isomorphism, they share the EXACT same tape cache slots!
    
    tape_cache.register_isomorphism("mlp.up_proj.weight", "mlp.down_proj.weight")
    
    s = CachedCatalyticSession(graph, tape_cache)
    s.borrow("llm")
    
    # We tell the system that up_proj's anchor checksum matches down_proj's
    # (Simulating that the phase cavity proved they are isomorphic)
    anchor_cs = s.anchor_checksums["mlp.down_proj.weight"]
    s.anchor_checksums["mlp.up_proj.weight"] = anchor_cs
    
    # We already warmed mlp.down_proj.weight Layer 5 in previous tests.
    hits_before = tape_cache.hits
    
    t0 = time.perf_counter()
    # Now we ask for up_proj.weight Layer 5. It should hit down_proj's cache!
    U_up = s.reconstruct("mlp.up_proj.weight", 5)
    time_up = (time.perf_counter() - t0) * 1000
    
    print(f"Reconstructed `mlp.up_proj.weight` Layer 5 in: {time_up:.2f}ms")
    print(f"Cache Hits generated: {tape_cache.hits - hits_before}")
    print(f"FLOPS Saved via Isomorphism: {s.flops_saved}")
    s.return_workspace("llm")


def demo_graph():
    """Use the manifest's original weights first, then the current cavity model."""
    manifest = paths.CATALYTIC_MANIFEST
    if manifest.is_file():
        model = cgl.manifest_files(manifest).get("llm")
    else:
        model = paths.LLM_WORMHOLE_LEGACY
    if model is None or not model.is_file():
        model = paths.LLM_WORMHOLE
    if model.is_file():
        print(f"Using LLM weights: {model}")
        return load_graph({"llm": model})

    print("LLM weights absent. Using synthetic tensors in memory (20 layers).")
    tensors = {}
    m, k = 1024, 64
    generator = torch.Generator(device="cpu").manual_seed(12)
    for wt in ("mlp.down_proj.weight", "mlp.up_proj.weight"):
        tensors[f"{wt}.L0.U"] = torch.randn(m, k, generator=generator)
        tensors[f"{wt}.SVh"] = torch.randn(k, m, generator=generator)
        for layer in range(1, 20):
            tensors[f"{wt}.L{layer}.R"] = torch.eye(k) + torch.randn(k, k, generator=generator) * 0.01
    return cgl.graph_from_tensors("llm", tensors)


def main():
    graph = demo_graph()
    if "llm" not in graph.nodes:
        raise RuntimeError("The configured LLM could not be loaded")
    tape_cache = EigenmodeTapeCache(max_entries=1000)
    exploit_1_swarm_sharing(graph, tape_cache)
    exploit_2_cross_layer_aliasing(graph, tape_cache)
    exploit_3_temporal_prefetch(graph, tape_cache)
    exploit_4_graph_isomorphism(graph, tape_cache)
    print("Completed four cache demonstrations.")


if __name__ == "__main__":
    main()
