# Harness argument checks for the onboarding grid and the padded-target experiment. No model loads.

import sys
from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest

from benchmark.tasks import set_stations
from scripts import run_harness as cli


# A dry run with a model enforces its grid. A model-free dry run still checks arbitrary lengths.
def test_dry_run_checks_only_the_selected_model_grid(monkeypatch):
    argv = ["run_harness", "--snapshot", ".", "--dry-run", "--contexts", "3", "10"]
    with patch.object(cli, "dry_run", autospec=True, return_value=pd.DataFrame()) as dry:
        for model in ("toto", "ag_naive", "ag_patchtst", "mask0_chronos2_recent"):
            monkeypatch.setattr(sys, "argv", [*argv, "--model", model])
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code == 2
        dry.assert_not_called()
        for options in ([], ["--model", "chronos2"]):
            monkeypatch.setattr(sys, "argv", [*argv, *options])
            cli.main()
            assert dry.call_args.args[-1] == (3, 10)


# Include near-misses (duplicate context, non-grid length and shifted stations) to test each restriction.
@pytest.mark.parametrize("options", [
    "--model chronos_bolt_base --contexts 28", "--contexts 28", "--model chronos2",
    "--model chronos2 --contexts 14", "--model chronos2 --contexts 28 28", "--model chronos2 --contexts 28 7",
    "--model chronos2 --contexts all", "--model chronos2 --contexts 28 --sensors EISHALLE",
    "--model chronos2 --contexts 28 --sensors MANEBACH_WEATHER_STATION EISHALLE",
    "--model chronos2 --contexts 28 --covariates stations96", "--model chronos2 --contexts 28 --covariates met_oracle",
    "--model chronos2 --contexts 28 --pooled", "--model chronos2 --contexts 28 --band-factor 1.2",
    "--model chronos2 --contexts 28 --mask-threshold 0.3",
    *[f"--model chronos2 --contexts 28 --target-days {day}" for day in (0, 6, 28)],
])
def test_bad_short_target_recipe_stops_before_dry_run(monkeypatch, options):
    args = options.split()
    if "--target-days" not in args:
        args += ["--target-days", "3"]
    monkeypatch.setattr(sys, "argv", ["run_harness", "--snapshot", ".", "--dry-run", *args])
    with patch.object(cli, "dry_run", autospec=True, return_value=pd.DataFrame()) as dry:
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        dry.assert_not_called()


# Check run provenance and the station roster before a forecast is attempted.
@pytest.mark.parametrize("task_set", ["october", "external"])
def test_short_target_recipe_and_station_selection(monkeypatch, task_set):
    model = cli.ZERO_SHOT["chronos2"]
    monkeypatch.setitem(cli.ZERO_SHOT, "chronos2", replace(model, build=lambda: (object(), {"revision": "pin"})))
    with patch.object(cli, "run", autospec=True) as run, patch.object(cli, "summarize", autospec=True):
        for days in (1, 2, 3, 4, 5, 7, 10, 14):
            for inputs in (None, "sun", "stations"):
                argv = ["run_harness", "--snapshot", ".", "--out", ".", "--task-set", task_set,
                        "--model", "chronos2", "--contexts", "28", "--target-days", str(days)]
                if inputs:
                    argv += ["--covariates", inputs]
                monkeypatch.setattr(sys, "argv", argv)
                cli.main()
                kwargs = run.call_args.kwargs
                assert run.call_args.args[1] == f"chronos2_new{days}" + (f"+{inputs}" if inputs else "")
                assert kwargs["model_params"] == {
                    "revision": "pin", "target_days": days, "base_model": "chronos2",
                    "target_masking": "mask_before_ffill_keep_grid",
                }
                assert tuple(kwargs["tasks"]) == set_stations(task_set)
                assert kwargs["context_days"] == (28,) and kwargs["covariates"] == inputs
