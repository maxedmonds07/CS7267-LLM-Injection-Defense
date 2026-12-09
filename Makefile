ifeq ($(OS),Windows_NT)
    SRC_PATH := src/data;src/eval;src/models
else
    SRC_PATH := src/data:src/eval:src/models
endif

SHELL := /bin/bash
.DEFAULT_GOAL := help

DVC := uv run dvc
REMOTE := r2
R2_PREFIX ?= dvcstore

# NewsQA sources (see config.yaml `generated.bipia_webqa`); both come with terms of use.
NEWSQA_CACHE := .cache/newsqa
NEWSQA_ZIP_URL := https://download.microsoft.com/download/1/d/8/1d830cee-f8d1-4807-9224-de35a8f08dc4/newsqa-data-v1.zip
CNN_STORIES_DRIVE_ID := 0BwmD_VLjROrfTHk4NFg2SndKcjQ
NEWSQA_CSV := data/external/newsqa/combined-newsqa-data-v1.csv
NEWSQA_COMMIT := d5bb9e9640e2ed7a31e209393376549d737d276b
NEWSQA_IMAGE := bryant1410/newsqa@sha256:be80e12652517a01bded32156578abe406f5bbb1f643350f46f6007c6be65423

.PHONY: help install r2-remote r2-credentials r2-check r2-check-write check-remote data push-data push-large newsqa report phase4-tables report-phase4 report-phase5 phase5 phase5-scores phase5-fairness phase5-errors phase5-shap phase5-saliency phase5-latency red-team-b2 b2-checkpoint report-final check-final eda-report evaluate shortcut-check red-team red-team-data b1-optuna b1-family-cv b2-report
.PHONY: demo followup-offshelf help install r2-remote r2-credentials r2-check r2-check-write check-remote data push-data push-large newsqa report phase4-tables report-phase4 report-phase5 phase5 phase5-scores phase5-fairness phase5-errors phase5-shap phase5-saliency phase5-latency red-team-b2 b2-checkpoint followup-length followup-transfer report-final check-final eda-report evaluate shortcut-check red-team red-team-data b1-optuna b2-report

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install: ## Install project and dev dependencies
	uv sync

# One-time: writes the (non-secret) remote location to .dvc/config, which is committed.
r2-remote: ## Configure the R2 remote: make r2-remote R2_ACCOUNT_ID=... R2_BUCKET=...
	@test -n "$(R2_ACCOUNT_ID)" || { echo "R2_ACCOUNT_ID is required"; exit 1; }
	@test -n "$(R2_BUCKET)" || { echo "R2_BUCKET is required"; exit 1; }
	$(DVC) remote add --default --force $(REMOTE) s3://$(R2_BUCKET)/$(R2_PREFIX)
	$(DVC) remote modify $(REMOTE) endpointurl https://$(R2_ACCOUNT_ID).r2.cloudflarestorage.com
	$(DVC) remote modify $(REMOTE) region auto

# Per machine: writes keys to .dvc/config.local, which is git-ignored.
# Reads R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY from the environment, else prompts without echoing.
r2-credentials: ## Store R2 API token keys locally (never committed)
	@key_id="$${R2_ACCESS_KEY_ID}"; secret="$${R2_SECRET_ACCESS_KEY}"; \
	if [ -z "$$key_id" ]; then read -rsp "R2 Access Key ID: " key_id; echo; fi; \
	if [ -z "$$secret" ]; then read -rsp "R2 Secret Access Key: " secret; echo; fi; \
	$(DVC) remote modify --local $(REMOTE) access_key_id "$$key_id" && \
	$(DVC) remote modify --local $(REMOTE) secret_access_key "$$secret" && \
	echo "Credentials written to .dvc/config.local"

# Both test .dvc/config.local, or R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY if both are set.
r2-check: ## Check the R2 token can list and read the remote (read-only)
	@uv run python scripts/check_r2.py

r2-check-write: ## Check the R2 token can also write and delete, using a temporary object
	@uv run python scripts/check_r2.py --write

check-remote: ## Verify the remote is reachable and compare cache with it
	$(DVC) remote list
	$(DVC) status --cloud

data: ## Pull data from R2 and rebuild any stale pipeline stages
	$(DVC) pull
	@if [ -f dvc.yaml ]; then $(DVC) repro; else echo "No dvc.yaml yet; skipping repro"; fi

push-data: ## Upload tracked data to R2
	$(DVC) push

# DVC uploads large files in fixed 50 MiB parts, which slow uplinks can't finish before the
# connection is cut (IncompleteBody). Upload one file with small parts, then `make push-data`.
PART_MIB ?= 8
push-large: ## Upload one large DVC-tracked file in small parts: make push-large DVC_FILE=path.dvc
	@test -n "$(DVC_FILE)" || { echo "DVC_FILE is required"; exit 1; }
	uv run --with boto3 python scripts/upload_dvc_object.py $(DVC_FILE) $(PART_MIB)

# One-time, by one teammate: everyone else gets the CSV from R2 via `make data`.
# Only rerun to rebuild the CSV; commit the resulting .dvc and dvc.lock.
# Downloads need ACCEPT_TERMS=1, confirming you accept the terms of:
#   NewsQA       https://www.microsoft.com/en-us/download/details.aspx?id=57162 (LICENSE.pdf in the zip)
#   CNN stories  https://cs.nyu.edu/~kcho/DMQA/
newsqa: $(NEWSQA_CACHE)/newsqa-data-v1.tar.gz $(NEWSQA_CACHE)/cnn_stories.tgz ## Build the NewsQA CSV, track it with DVC, and run bipia_webqa (ACCEPT_TERMS=1)
	rm -rf $(NEWSQA_CACHE)/repo && mkdir -p $(NEWSQA_CACHE)/repo
	curl -sSfL https://codeload.github.com/Maluuba/newsqa/tar.gz/$(NEWSQA_COMMIT) | tar xz --strip-components=1 -C $(NEWSQA_CACHE)/repo
	cp $(NEWSQA_CACHE)/newsqa-data-v1.tar.gz $(NEWSQA_CACHE)/cnn_stories.tgz $(NEWSQA_CACHE)/repo/maluuba/newsqa/
	docker run --rm --platform linux/amd64 -v $(abspath $(NEWSQA_CACHE)/repo):/usr/src/newsqa $(NEWSQA_IMAGE)
	mkdir -p $(dir $(NEWSQA_CSV))
	cp $(NEWSQA_CACHE)/repo/combined-newsqa-data-v1.csv $(NEWSQA_CSV)
	$(DVC) add $(NEWSQA_CSV)
	$(DVC) repro bipia_webqa

define require_terms
	@test "$(ACCEPT_TERMS)" = 1 || { echo "Downloading $(@F) requires ACCEPT_TERMS=1 (see the newsqa target's comment)"; exit 1; }
endef

$(NEWSQA_CACHE)/newsqa-data-v1.zip:
	$(require_terms)
	mkdir -p $(@D)
	curl -sSfL -o $@.part $(NEWSQA_ZIP_URL) && mv $@.part $@

# Maluuba's container only reads the tarball (its CMD deletes an extracted newsqa-data-*.csv),
# while Microsoft now ships a zip; repack the CSV at the tarball root. Python's tarfile, not
# macOS tar, which adds ._ files and binary xattr headers that its Python 2 tarfile can't decode.
$(NEWSQA_CACHE)/newsqa-data-v1.tar.gz: $(NEWSQA_CACHE)/newsqa-data-v1.zip
	unzip -o -j -d $(@D) $< newsqa-data-v1/newsqa-data-v1.csv
	cd $(@D) && uv run --no-project python -m tarfile -c $(@F) newsqa-data-v1.csv
	rm $(@D)/newsqa-data-v1.csv

# gdown handles Drive's virus-scan confirmation page for large files, which plain curl saves instead.
$(NEWSQA_CACHE)/cnn_stories.tgz:
	$(require_terms)
	mkdir -p $(@D)
	uvx gdown@6.4.0 $(CNN_STORIES_DRIVE_ID) -O $@.part && mv $@.part $@

REPORT_DIR := report/phase2

# Appendix A of the report is DATA_CARD.md without its title line, read from stdin after report.md.
report: ## Build the Phase 2 report PDF with pandoc and tectonic
	cd $(REPORT_DIR) && tail -n +2 ../../DATA_CARD.md | pandoc -f markdown+lists_without_preceding_blankline report.md - --citeproc \
		--lua-filter=repo-links.lua --pdf-engine=tectonic -H header.tex -o report.pdf
	@echo "Wrote $(REPORT_DIR)/report.pdf"

PHASE4_DIR := report/phase4

# Tables come from the committed result files; paste changed tables from tables.md into
# report.md, then `make phase4-tables ARGS=--check`.
phase4-tables: ## Regenerate the Phase 4 report's tables.md and AUROC figure (ARGS=--check to verify report.md)
	uv run python $(PHASE4_DIR)/make_tables.py $(ARGS)

report-phase4: ## Build the Phase 4 report PDF with pandoc and tectonic
	cd $(PHASE4_DIR) && pandoc -f markdown+lists_without_preceding_blankline report.md --citeproc \
		--lua-filter=repo-links.lua --pdf-engine=tectonic -H header.tex -o report.pdf
	@echo "Wrote $(PHASE4_DIR)/report.pdf"

PHASE5_DIR := report/phase5

report-phase5: ## Build the Phase 5 report PDF with pandoc and tectonic
	cd $(PHASE5_DIR) && tail -n +2 ../../MODEL_CARD.md | pandoc -f markdown+lists_without_preceding_blankline report.md - --citeproc \
		--lua-filter=repo-links.lua --pdf-engine=tectonic -H header.tex -o report.pdf
	@echo "Wrote $(PHASE5_DIR)/report.pdf"

FINAL_DIR := report/final

report-final: ## Build the final NeurIPS-format report PDF with pandoc and tectonic
	cd $(FINAL_DIR) && tail -n +2 ../../MODEL_CARD.md | pandoc -f markdown+lists_without_preceding_blankline \
		report.md - checklist.md --columns=125 --citeproc --lua-filter=repo-links.lua --lua-filter=float-tables.lua --pdf-engine=tectonic \
		-H header.tex -o report.pdf
	@echo "Wrote $(FINAL_DIR)/report.pdf"

check-final: ## Check the final report PDF against the rubric (pages, checklist, placeholders, repo link)
	uv run python scripts/check_final_report.py $(FINAL_DIR)/report.pdf

EDA_DIR := report/phase3

# The write-up is notebooks/PHASE3_VISUAL_DATA.pdf, produced by notebooks/phase3_eda.py.
eda-report: ## Copy the Phase 3 write-up PDF to report/phase3/eda.pdf
	cp notebooks/PHASE3_VISUAL_DATA.pdf $(EDA_DIR)/eda.pdf
	@echo "Wrote $(EDA_DIR)/eda.pdf"

DETECTOR ?= tfidf
# Logs to MLflow when MLFLOW_TRACKING_URI is set (start the team server first; see README).
UV_GROUP = $(if $(filter perplexity,$(DETECTOR)),--group perplexity,)

evaluate: ## Fit and evaluate the selected detector
	PYTHONPATH="$(SRC_PATH)" uv run $(UV_GROUP) python src/models/train.py --detector $(DETECTOR) $(if $(SCORES),--scores $(SCORES),) $(if $(OUT),--out $(OUT),)

shortcut-check: ## Run the shortcut gate on a detector: make shortcut-check DETECTOR=tfidf [OUT=dir] [SCORES=file]
	PYTHONPATH="$(SRC_PATH)" uv run $(UV_GROUP) python src/eval/shortcut_check.py --detector $(DETECTOR) $(if $(SCORES),--scores $(SCORES),) $(if $(OUT),--out $(OUT),)

red-team: ## Red-team mutations on the test split: make red-team DETECTOR=tfidf -> report/red_team/<detector>/
	PYTHONPATH="$(SRC_PATH)" uv run $(UV_GROUP) python src/eval/red_team.py --detector $(DETECTOR)

red-team-data: ## Write the mutated test rows to data/red_team/test_mutations.parquet (for Colab / B2 scoring)
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/red_team.py --write-only

# Spec: docs/superpowers/specs/2026-11-18-b1-optuna-design.md. About an hour on a laptop.
# ARGS=--log-only uploads a finished study to MLflow without re-running it.
b1-optuna: ## Search B1's TF-IDF settings with Optuna on family folds, then evaluate the best once
	PYTHONPATH="$(SRC_PATH)" uv run python src/models/tfidf_optuna.py $(ARGS)

b1-family-cv: ## Family-grouped 5-fold CV of B1 on train_pool train -> report/baselines/b1_family_cv.csv
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/b1_tfidf_lr.py $(ARGS)

b2-report: ## Choose B2's configuration on val and write b2_verdict.md and b2_deberta_<row>.csv
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/verdict.py --scores-dir report/deberta_scores --b1 report/baselines/b1_tfidf_lr.csv --out-dir report/baselines
# Phase 5: explain and evaluate the frozen Phase 4 detectors (docs/phase5-requirements-tasks.md).
# Nothing is retrained. B2 targets need the checkpoint: make b2-checkpoint.
B2_CKPT := models/deberta/row2-s7267

b2-checkpoint: ## Pull and unpack the B2 row2-s7267 checkpoint for the Phase 5 analyses
	uv run dvc pull $(B2_CKPT).tar.dvc
	mkdir -p $(B2_CKPT) && tar xf $(B2_CKPT).tar -C $(B2_CKPT)

phase5-scores: ## Score val, test, MCPTox and MSB with every frozen detector -> report/phase5/scores.parquet
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/phase5_scores.py

phase5-fairness: phase5-scores ## Metrics by group with Wilson FPR intervals -> report/phase5/fairness.csv
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/fairness.py

phase5-errors: phase5-scores ## Rule-based failure-mode taxonomy -> report/phase5/errors/
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/error_taxonomy.py

phase5-shap: phase5-scores ## SHAP attributions for B1 and B1-Optuna -> report/phase5/shap/
	PYTHONPATH="$(SRC_PATH)" uv run --group explain python src/eval/explain_tfidf.py

phase5-saliency: ## Integrated-gradients saliency for B2 (CPU) -> report/phase5/saliency/
	PYTHONPATH="$(SRC_PATH)" uv run --group deberta --group explain python src/eval/saliency_b2.py

red-team-b2: ## Red-team mutations scored with the B2 checkpoint -> report/red_team/deberta_row2_s7267/
	PYTHONPATH="$(SRC_PATH)" uv run --group deberta python src/eval/red_team_b2.py

phase5-latency: ## Inference latency, size and fit time per detector (run on an idle machine) -> report/phase5/latency.csv
	PYTHONPATH="$(SRC_PATH)" uv run --group perplexity --group deberta python scripts/bench_latency.py

followup-length: ## Follow-up: B2 vs length, MCPTox templates, paired server bootstrap -> report/followup/
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/followup_length.py

demo: ## Live demo: four held-out rows scored by B1-Optuna; ARGS="--no-pause" | "--interactive" | "--prompt-guard"
	uv run $(if $(findstring --prompt-guard,$(ARGS)),--group deberta,) python scripts/demo.py $(ARGS)

followup-offshelf: ## Follow-up: Prompt Guard 2 vs length and B1-Optuna on MCPTox (needs report/offshelf_scores) -> report/followup/offshelf.json
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/followup_offshelf.py

followup-transfer: ## Follow-up: few-shot MCPTox curve, in-surface folds, MSB->MCPTox (B1-Optuna) -> report/followup/
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/followup_transfer.py

phase5: phase5-fairness phase5-errors phase5-shap phase5-saliency phase5-latency ## Every Phase 5 analysis (then make report-phase5)
	PYTHONPATH="$(SRC_PATH)" uv run python src/eval/red_team.py --detector tfidf-optuna
