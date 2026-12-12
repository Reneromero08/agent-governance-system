CC ?= gcc
CFLAGS ?= -O2 -std=gnu11 -Wall -Wextra -Werror
PYTHON ?= python3

.PHONY: all test clean slot2

SLOT2_DIR := ../../../../baselines/b08_phase_bm_reference/phase6_construct_terminus/10_cross_core_wormhole/slot2_pdn
SLOT2_DEPS := $(SLOT2_DIR)/slot2_pdn_lockin.c $(SLOT2_DIR)/slot2_pdn_run.h
SLOT2_INCLUDES := -iquote . -iquote $(SLOT2_DIR)

# Both capture manifests pin the original source hash. Translate its moved
# header on the compiler's input stream so the recorded file stays intact.
SLOT2_SOURCE = sed 's|"[.][.]/[.][.]/14_noncollapse_frontier/carrier_witness_closure/carrier_witness_raw[.]h"|"carrier_witness_raw.h"|' $(SLOT2_DIR)/slot2_pdn_lockin.c

all: test_carrier_witness_raw

test_carrier_witness_raw: test_carrier_witness_raw.c carrier_witness_raw.c carrier_witness_raw.h
	$(CC) $(CFLAGS) test_carrier_witness_raw.c carrier_witness_raw.c -o $@

test_slot2_witness: test_slot2_witness.c carrier_witness_raw.c carrier_witness_raw.h $(SLOT2_DEPS)
	{ echo '#define main slot2_program_main'; $(SLOT2_SOURCE); cat $<; } | \
		$(CC) $(CPPFLAGS) $(SLOT2_INCLUDES) $(CFLAGS) -pthread -x c - carrier_witness_raw.c -o $@ -lm

slot2: carrier_witness_raw.c carrier_witness_raw.h $(SLOT2_DEPS)
	$(SLOT2_SOURCE) | $(CC) $(CPPFLAGS) $(SLOT2_INCLUDES) -O2 -pthread -Wall -Wextra -Werror \
		-march=amdfam10 -x c - carrier_witness_raw.c -o $@ -lm

test: test_carrier_witness_raw test_slot2_witness
	./test_carrier_witness_raw
	./test_slot2_witness
	$(PYTHON) test_carrier_witness_validate.py
	$(PYTHON) test_carrier_witness_finalize.py
	$(PYTHON) replication_discrepancy/test_replication_discrepancy.py
	$(PYTHON) theory_gate_audit/test_reconcile_gate_layers.py
	$(PYTHON) theory_gate_audit/test_transfer_geometry.py
	$(PYTHON) theory_gate_audit/test_carrier_consolidation.py
	$(PYTHON) theory_gate_audit/verify_authority_stack.py
	$(PYTHON) -m py_compile audit_existing_t300.py carrier_witness_validate.py carrier_witness_manifest.py carrier_witness_finalize.py \
		replication_discrepancy/analyze_replication_discrepancy.py replication_discrepancy/test_replication_discrepancy.py \
		theory_gate_audit/complex_geometry.py theory_gate_audit/analyze_transfer_geometry.py \
		theory_gate_audit/analyze_carrier_consolidation.py theory_gate_audit/run_carrier_consolidation.py \
		theory_gate_audit/reconcile_gate_layers.py theory_gate_audit/test_reconcile_gate_layers.py \
		theory_gate_audit/test_transfer_geometry.py theory_gate_audit/test_carrier_consolidation.py \
		theory_gate_audit/verify_authority_stack.py

clean:
	rm -f test_carrier_witness_raw test_slot2_witness slot2
