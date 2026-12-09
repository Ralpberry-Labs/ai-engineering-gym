.PHONY: check test validate site serve readme

check: test validate        ## everything CI would run, locally

test:
	python3 -m unittest discover -s tests -v

validate:
	python3 -m aigym validate

site:
	python3 -m aigym site --out docs

serve:
	python3 -m aigym site --out docs --serve

readme:
	python3 scripts/readme_table.py
