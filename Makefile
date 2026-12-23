.PHONY: run review test eval

run:
	uv run python alpr.py assets/sample_gate.mp4 --format AAA9999 --format 9AAA999 --overwrite

review:
	uv run python review.py

test:
	uv run pytest -q

eval: evals/out/test_gate.mp4
	uv run python -m evals.evaluate

evals/out/test_gate.mp4:
	uv run python -m evals.make_clip
