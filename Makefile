PYTHON ?= .venv/bin/python
TYPST ?= typst
EXPERIMENTS := $(patsubst %/,%,$(dir $(wildcard experiments/[0-9][0-9]_*/run.py)))

.PHONY: help docs paper numbers figures theory-figures tasks compute summarize check smoke all summaries list clean

help:
	@echo 'make docs                      the PDF of every Typst document under docs/, next to its source'
	@echo 'make paper                     the PDF of the ICML paper, docs/paper/main.pdf (LaTeX, latexmk)'
	@echo 'make numbers                   check the measured numbers of the document and print the aggregated ones of the paper'
	@echo 'make figures                   the figures of every experiment and the synthetic figures'
	@echo 'make theory-figures            only the synthetic figures (docs/figures/figures.py)'
	@echo 'make tasks                     check every task against its definition and the tokenizers of the models'
	@echo 'make compute E=NN_name [ARGS=] one stage of one experiment (also summarize, check)'
	@echo 'make summaries                 summarize every experiment (those without raw results keep their summary)'
	@echo 'make smoke                     every stage of every experiment with --smoke (tiny-llama, CPU, outputs under .temp/smoke/)'
	@echo 'make all                       every experiment in order: compute, summarize (needs GPUs)'
	@echo 'make list                      list the experiments'
	@echo 'make clean                     remove caches and LaTeX by-products'

TYP := $(shell find docs -name '*.typ' -not -name '* *')
MODULES := $(sort $(shell sed -n 's|^\#import "/\(docs/[^"]*\.typ\)".*|\1|p' $(TYP)))
DOCS := $(filter-out $(MODULES),$(TYP))

docs: $(DOCS:.typ=.pdf)

docs/%.pdf: docs/%.typ $(MODULES) $(wildcard docs/*.bib docs/figures/*.pdf experiments/*/figures/*.pdf)
	$(TYPST) compile --root . $< $@

paper:
	cd docs/paper && latexmk -interaction=nonstopmode -halt-on-error main.tex </dev/null

numbers:
	$(PYTHON) docs/paper/paper_numbers.py
	$(PYTHON) docs/notes/notes_numbers.py

figures: theory-figures
	@for e in $(EXPERIMENTS); do if grep -q '^def figures' $$e/run.py; then $(PYTHON) src/run.py $$e figures || exit 1; fi; done

theory-figures:
	$(PYTHON) docs/figures/figures.py

tasks:
	$(PYTHON) src/core/check_tasks.py

compute summarize check:
	@test -n "$(E)" || (echo 'usage: make $@ E=NN_name [ARGS="--key value ..."]' && exit 1)
	$(PYTHON) src/run.py $(E) $@ $(ARGS)

smoke:
	@for e in $(EXPERIMENTS); do \
		$(PYTHON) src/run.py $$e compute --smoke --force && $(PYTHON) src/run.py $$e summarize --smoke || exit 1; \
		for s in figures check; do if grep -q "^def $$s" $$e/run.py; then $(PYTHON) src/run.py $$e $$s --smoke || exit 1; fi; done; \
	done

summaries:
	@for e in $(EXPERIMENTS); do $(PYTHON) src/run.py $$e summarize || exit 1; done

all:
	@for e in $(EXPERIMENTS); do $(PYTHON) src/run.py $$e compute && $(PYTHON) src/run.py $$e summarize || exit 1; done

list:
	@for e in $(EXPERIMENTS); do echo $$e; done

clean:
	find . -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
	find . -name .DS_Store -not -path './.venv/*' -delete
	rm -rf .ruff_cache docs/paper/build
