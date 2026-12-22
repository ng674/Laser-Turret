.PHONY: test demo check setup-sim check-sim test-bench test-pico

test:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -v

demo:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m laser_turret.demo

setup-sim:
	./scripts/bootstrap_simulation.sh

check-sim:
	.venv/bin/python scripts/check_simulation_environment.py
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

test-bench:
	cd hardware/bench && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s . -p 'test_*.py' -v

test-pico:
	cd hardware/pico_control && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_switch_controller.py

check: test test-bench test-pico
	git diff --check
