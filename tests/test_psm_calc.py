"""Full test suite for propensity-score-matching-cli.

Run with: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from psm_calc import (  # noqa: E402
    __version__,
    balance_comparison,
    balance_table,
    binary_effect,
    compute_weights,
    continuous_effect,
    fit_logistic,
    load_csv,
    love_plot_svg,
    match_cohort,
    ps_mirror_histogram_svg,
)
from psm_calc.numeric import (  # noqa: E402
    kish_ess,
    norm_cdf,
    norm_ppf,
    quantile,
    solve,
)

DATASET = ROOT / "data" / "psm_synthetic_cohort.csv"
COVARIATES = ["age", "biomarker", "hypertension", "diabetes", "ckd"]
R_SCRIPT = ROOT / "examples" / "r_psm_cross_check.R"


def load_rows(path: Path) -> list[dict[str, str]]:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return list(csv.DictReader(lines))


def close(actual: float, expected: float, places: int = 9) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=10 ** (-places)):
        raise AssertionError(f"{actual!r} != {expected!r} within 1e-{places}")


class NumericTest(unittest.TestCase):
    def test_normal_quantiles(self) -> None:
        close(norm_ppf(0.975), 1.959963984540054, 12)
        close(norm_ppf(0.5), 0.0, 14)
        for p in (0.001, 0.025, 0.3, 0.7, 0.99):
            close(norm_cdf(norm_ppf(p)), p, 12)

    def test_solve_and_quantile(self) -> None:
        result = solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
        close(result[0], 0.8, 12)
        close(result[1], 1.4, 12)
        close(quantile([1, 2, 3, 4], 0.5), 2.5, 12)
        close(quantile([1, 2, 3, 4], 0.25), 1.75, 12)

    def test_kish_ess(self) -> None:
        close(kish_ess([1.0, 1.0, 1.0, 1.0]), 4.0, 12)
        close(kish_ess([1.0, 3.0]), 16.0 / 10.0, 12)


class LogisticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.rows = load_csv(DATASET)
        cls.model = fit_logistic(cls.rows, "treatment", COVARIATES)

    def test_coefficients_match_r_glm(self) -> None:
        expected = {
            "(Intercept)": -4.60392747799704,
            "age": 0.0326607856981676,
            "biomarker": 0.0279039388773038,
            "hypertension": 0.540767177204429,
            "diabetes": 0.590397923175741,
            "ckd": 1.24291862484039,
        }
        for coefficient in self.model["coefficients"]:
            close(coefficient["beta"], expected[coefficient["term"]], 9)

    def test_standard_errors_match_r_glm(self) -> None:
        expected = {
            "(Intercept)": 0.960937776258881,
            "age": 0.0127893480520527,
            "biomarker": 0.00735349294770548,
            "hypertension": 0.261525283599577,
            "diabetes": 0.284938668218239,
            "ckd": 0.317202680812557,
        }
        for coefficient in self.model["coefficients"]:
            close(coefficient["se"], expected[coefficient["term"]], 9)

    def test_c_statistic_and_ps(self) -> None:
        close(self.model["c_statistic"], 0.712799850074962, 10)
        close(self.model["ps"][0], 0.529702592486178, 9)
        close(self.model["logit_ps"][0], 0.118950426265863, 9)
        close(self.model["ps"][1], 0.235101940501755, 9)
        self.assertEqual(self.model["n"], 300)
        self.assertEqual(self.model["n_treated"], 116)
        self.assertEqual(self.model["iterations"], 4)

    def test_or_and_ci_are_consistent(self) -> None:
        for coefficient in self.model["coefficients"]:
            close(coefficient["odds_ratio"], math.exp(coefficient["beta"]), 12)
            self.assertLess(coefficient["or_ci_lower"], coefficient["odds_ratio"])
            self.assertGreater(coefficient["or_ci_upper"], coefficient["odds_ratio"])


class MatchingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.rows = load_csv(DATASET)
        cls.model = fit_logistic(cls.rows, "treatment", COVARIATES)
        cls.before = balance_table(cls.rows, "treatment", COVARIATES)
        cls.result = match_cohort(cls.rows, "treatment", cls.model["ps"], ratio=1)
        cls.after = balance_table(
            [cls.rows[i] for i in cls.result["matched_indices"]], "treatment", COVARIATES
        )

    def test_caliper_is_hard_constraint(self) -> None:
        caliper = self.result["caliper"]
        self.assertAlmostEqual(caliper, 0.178795974120034, places=9)
        for pair in self.result["pairs"]:
            self.assertLessEqual(pair["distance"], caliper + 1e-12)

    def test_no_duplicate_controls_without_replacement(self) -> None:
        controls = self.result["matched_control_indices"]
        self.assertEqual(len(controls), len(set(controls)))
        self.assertEqual(self.result["n_pairs"], 93)
        self.assertEqual(self.result["n_treated_matched"], 93)
        self.assertEqual(self.result["n_control_matched"], 93)

    def test_balance_improves_below_threshold(self) -> None:
        self.assertGreater(self.before["max_abs_smd"], 0.4)
        self.assertLess(self.after["max_abs_smd"], 0.10)
        self.assertLess(self.after["max_abs_smd"], self.before["max_abs_smd"] / 4.0)
        self.assertTrue(self.after["all_balanced"])

    def test_one_to_two_matching(self) -> None:
        result = match_cohort(self.rows, "treatment", self.model["ps"], ratio=2)
        self.assertEqual(result["n_pairs"], 148)
        self.assertEqual(result["n_treated_matched"], 74)
        self.assertEqual(result["n_control_matched"], 148)
        self.assertEqual(len(set(result["matched_control_indices"])), 148)
        for entry in result["sets"]:
            self.assertEqual(len(entry["controls"]), 2)
        after = balance_table(
            [self.rows[i] for i in result["matched_indices"]], "treatment", COVARIATES
        )
        self.assertLess(after["max_abs_smd"], 0.10)
        self.assertTrue(after["all_balanced"])

    def test_with_replacement_reuses_controls(self) -> None:
        result = match_cohort(self.rows, "treatment", self.model["ps"], ratio=1, replace=True)
        self.assertEqual(result["n_pairs"], 113)
        self.assertLess(result["n_control_unique"], result["n_control_matched"])


class WeightingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.rows = load_csv(DATASET)
        cls.model = fit_logistic(cls.rows, "treatment", COVARIATES)

    def test_weight_formulas(self) -> None:
        ate = compute_weights(self.rows, "treatment", self.model["ps"], estimand="ate")
        att = compute_weights(self.rows, "treatment", self.model["ps"], estimand="att")
        stabilized = compute_weights(
            self.rows, "treatment", self.model["ps"], estimand="stabilized_ate"
        )
        overlap = compute_weights(self.rows, "treatment", self.model["ps"], estimand="overlap")
        prevalence = self.model["n_treated"] / self.model["n"]
        for i in range(10):
            y = int(float(self.rows[i]["treatment"]))
            p = self.model["ps"][i]
            close(ate["weights"][i], 1.0 / p if y else 1.0 / (1.0 - p), 12)
            close(att["weights"][i], 1.0 if y else p / (1.0 - p), 12)
            close(
                stabilized["weights"][i],
                prevalence / p if y else (1.0 - prevalence) / (1.0 - p),
                12,
            )
            close(overlap["weights"][i], 1.0 - p if y else p, 12)

    def test_overlap_weights_exactly_balance(self) -> None:
        overlap = compute_weights(self.rows, "treatment", self.model["ps"], estimand="overlap")
        table = balance_table(self.rows, "treatment", COVARIATES, weights=overlap["weights"])
        self.assertLess(table["max_abs_smd"], 1e-12)
        for row in table["rows"]:
            self.assertLess(abs(row["smd"]), 1e-12)

    def test_iptw_balance_and_ess(self) -> None:
        for estimand, limit in (
            ("ate", 0.06),
            ("att", 0.10),
            ("stabilized_ate", 0.06),
        ):
            weights = compute_weights(self.rows, "treatment", self.model["ps"], estimand=estimand)
            table = balance_table(self.rows, "treatment", COVARIATES, weights=weights["weights"])
            self.assertLess(table["max_abs_smd"], limit)
            self.assertTrue(table["all_balanced"])
            self.assertGreater(weights["summary"]["ess_overall"], 0.0)
            self.assertLessEqual(weights["summary"]["ess_overall"], 300.0)
        close(
            compute_weights(self.rows, "treatment", self.model["ps"], estimand="ate")["summary"][
                "ess_overall"
            ],
            231.201385830069,
            6,
        )

    def test_trim_winsorizes_and_reports_ess(self) -> None:
        plain = compute_weights(self.rows, "treatment", self.model["ps"], estimand="ate")
        trimmed = compute_weights(
            self.rows, "treatment", self.model["ps"], estimand="ate", trim=0.01
        )
        self.assertGreater(trimmed["n_winsorized"], 0)
        self.assertLessEqual(max(trimmed["weights"]), max(plain["weights"]))
        self.assertGreaterEqual(
            trimmed["summary"]["ess_overall"], plain["summary"]["ess_overall"]
        )
        self.assertEqual(trimmed["trim"], 0.01)


class EffectsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.rows = load_csv(DATASET)
        cls.model = fit_logistic(cls.rows, "treatment", COVARIATES)

    def test_unadjusted_binary_effect(self) -> None:
        effect = binary_effect(self.rows, "treatment", "outcome_event")
        treated = [r for r in self.rows if int(float(r["treatment"])) == 1]
        control = [r for r in self.rows if int(float(r["treatment"])) == 0]
        p1 = sum(float(r["outcome_event"]) for r in treated) / len(treated)
        p0 = sum(float(r["outcome_event"]) for r in control) / len(control)
        close(effect["risk_treated"], p1, 12)
        close(effect["risk_control"], p0, 12)
        close(effect["risk_difference"]["estimate"], p1 - p0, 12)
        close(effect["risk_ratio"]["estimate"], p1 / p0, 12)
        close(
            effect["odds_ratio"]["estimate"],
            (p1 / (1 - p1)) / (p0 / (1 - p0)),
            12,
        )
        close(effect["risk_difference"]["estimate"], 0.0361694152923538, 10)

    def test_matched_and_iptw_effects(self) -> None:
        result = match_cohort(self.rows, "treatment", self.model["ps"], ratio=1)
        matched = [self.rows[i] for i in result["matched_indices"]]
        matched_effect = binary_effect(matched, "treatment", "outcome_event")
        close(matched_effect["risk_difference"]["estimate"], -0.032258064516129, 10)
        weights = compute_weights(self.rows, "treatment", self.model["ps"], estimand="ate")
        iptw_effect = binary_effect(
            self.rows, "treatment", "outcome_event", weights=weights["weights"]
        )
        close(iptw_effect["risk_difference"]["estimate"], -0.0274035638469709, 9)

    def test_continuous_effect(self) -> None:
        effect = continuous_effect(self.rows, "treatment", "outcome_los")
        close(effect["mean_difference"]["estimate"], 3.12454272863568, 9)
        result = match_cohort(self.rows, "treatment", self.model["ps"], ratio=1)
        matched = [self.rows[i] for i in result["matched_indices"]]
        matched_effect = continuous_effect(matched, "treatment", "outcome_los")
        close(matched_effect["mean_difference"]["estimate"], 2.11591397849462, 9)


class SvgTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.rows = load_csv(DATASET)
        cls.model = fit_logistic(cls.rows, "treatment", COVARIATES)
        cls.result = match_cohort(cls.rows, "treatment", cls.model["ps"], ratio=1)
        cls.before = balance_table(cls.rows, "treatment", COVARIATES)
        cls.after = balance_table(
            [cls.rows[i] for i in cls.result["matched_indices"]], "treatment", COVARIATES
        )
        cls.comparison = balance_comparison(cls.before, cls.after)

    def test_love_plot_is_well_formed_and_deterministic(self) -> None:
        first = love_plot_svg(self.comparison)
        second = love_plot_svg(self.comparison)
        self.assertEqual(first, second)
        root = ET.fromstring(first)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("stroke-dasharray", first)
        self.assertIn("0.10 threshold", first)
        self.assertEqual(first.count("<circle"), len(COVARIATES) + 1)  # legend + rows
        # One legend diamond plus one diamond per covariate.
        self.assertEqual(first.count("<polygon"), len(COVARIATES) + 1)

    def test_mirror_histogram_is_well_formed_and_deterministic(self) -> None:
        matched = [self.rows[i] for i in self.result["matched_indices"]]
        args = (
            self.model["ps"],
            [int(float(r["treatment"])) for r in self.rows],
            [self.model["ps"][i] for i in self.result["matched_indices"]],
            [int(float(r["treatment"])) for r in matched],
        )
        first = ps_mirror_histogram_svg(*args)
        second = ps_mirror_histogram_svg(*args)
        self.assertEqual(first, second)
        root = ET.fromstring(first)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("Before matching", first)
        self.assertIn("After matching", first)
        self.assertIn("Treated (up)", first)
        self.assertIn("Control (down)", first)


class CliTest(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        proc = subprocess.run(
            [sys.executable, "-m", "psm_calc", *args],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc

    def base(self) -> list[str]:
        return [
            str(DATASET),
            "--treatment",
            "treatment",
            "--covariates",
            ",".join(COVARIATES),
            "--outcome",
            "outcome_event",
        ]

    def test_fit_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fitted.csv"
            proc = self.run_cli("fit", *self.base(), "--csv-out", str(out), "--json")
            payload = json.loads(proc.stdout)
            close(payload["model"]["c_statistic"], 0.712799850074962, 10)
            self.assertTrue(out.exists())
            header = out.read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertIn("ps", header)
            self.assertIn("logit_ps", header)

    def test_match_json_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            matched = Path(tmp) / "matched.csv"
            love = Path(tmp) / "love.svg"
            mirror = Path(tmp) / "mirror.svg"
            proc = self.run_cli(
                "match",
                *self.base(),
                "--ratio",
                "1",
                "--matched-csv",
                str(matched),
                "--love-svg",
                str(love),
                "--mirror-svg",
                str(mirror),
                "--json",
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["matching"]["n_pairs"], 93)
            self.assertLess(payload["balance_after"]["max_abs_smd"], 0.10)
            self.assertTrue(love.exists())
            self.assertTrue(mirror.exists())
            ET.parse(love)
            ET.parse(mirror)
            self.assertIn("matched", matched.read_text(encoding="utf-8").splitlines()[0])

    def test_iptw_json_trim_and_love(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            love = Path(tmp) / "love.svg"
            proc = self.run_cli(
                "iptw",
                *self.base(),
                "--estimand",
                "overlap",
                "--trim",
                "0.01",
                "--love-svg",
                str(love),
                "--json",
            )
            payload = json.loads(proc.stdout)
            self.assertGreater(payload["weighting"]["n_winsorized"], 0)
            # Winsorization perturbs exact overlap balance slightly, but the
            # weighted SMDs stay far below the 0.10 threshold.
            self.assertLess(payload["balance_after"]["max_abs_smd"], 0.01)
            self.assertTrue(payload["balance_after"]["all_balanced"])
            self.assertTrue(love.exists())

    def test_balance_weights_and_matched_subset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weighted = Path(tmp) / "weighted.csv"
            matched = Path(tmp) / "matched.csv"
            self.run_cli(
                "iptw", *self.base(), "--estimand", "ate", "--csv-out", str(weighted), "--json"
            )
            proc = self.run_cli(
                "balance",
                str(weighted),
                "--treatment",
                "treatment",
                "--covariates",
                ",".join(COVARIATES),
                "--weights",
                "weight",
                "--json",
            )
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["weighted"])
            self.assertLess(payload["table"]["max_abs_smd"], 0.06)

            self.run_cli("match", *self.base(), "--matched-csv", str(matched), "--json")
            proc = self.run_cli(
                "balance",
                str(matched),
                "--treatment",
                "treatment",
                "--covariates",
                ",".join(COVARIATES),
                "--matched-col",
                "matched",
                "--json",
            )
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["matched_subset"])
            self.assertLess(payload["table"]["max_abs_smd"], 0.10)

    def test_help_and_version(self) -> None:
        self.assertIn("fit", self.run_cli("--help").stdout)
        self.assertIn(__version__, self.run_cli("--version").stdout)


class RCrossCheckTest(unittest.TestCase):
    def test_live_r_glm_and_balance(self) -> None:
        if shutil.which("Rscript") is None:
            self.skipTest("Rscript not installed")
        with tempfile.TemporaryDirectory() as tmp:
            ps_csv = Path(tmp) / "ps.csv"
            proc = subprocess.run(
                ["Rscript", str(R_SCRIPT), str(DATASET), str(ps_csv)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            values: dict[str, float] = {}
            for line in proc.stdout.splitlines():
                if "\t" in line:
                    key, value = line.split("\t", 1)
                    values[key] = float(value)

            _, rows = load_csv(DATASET)
            model = fit_logistic(rows, "treatment", COVARIATES)
            by_term = {c["term"]: c for c in model["coefficients"]}
            for term in ["(Intercept)", *COVARIATES]:
                close(by_term[term]["beta"], values[f"coef.{term}"], 9)
                close(by_term[term]["se"], values[f"se.{term}"], 9)
            close(model["c_statistic"], values["c_statistic"], 10)

            r_ps = list(csv.DictReader(ps_csv.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(r_ps), 300)
            for row, ps, logit_ps in zip(r_ps, model["ps"], model["logit_ps"]):
                close(ps, float(row["ps"]), 10)
                close(logit_ps, float(row["logit_ps"]), 9)

            before = balance_table(rows, "treatment", COVARIATES)
            result = match_cohort(rows, "treatment", model["ps"], ratio=1)
            after = balance_table(
                [rows[i] for i in result["matched_indices"]], "treatment", COVARIATES
            )
            for row in before["rows"]:
                close(row["smd"], values[f"smd_before.{row['covariate']}"], 8)
            for row in after["rows"]:
                close(row["smd"], values[f"smd_after.{row['covariate']}"], 8)
            close(result["caliper"], values["caliper"], 10)
            self.assertEqual(result["n_pairs"], int(values["n_pairs"]))

            for estimand in ("ate", "att", "stabilized_ate", "overlap"):
                weights = compute_weights(
                    rows, "treatment", model["ps"], estimand=estimand
                )
                close(
                    weights["summary"]["ess_overall"], values[f"ess_{estimand}"], 6
                )
                table = balance_table(
                    rows, "treatment", COVARIATES, weights=weights["weights"]
                )
                for row in table["rows"]:
                    close(
                        row["smd"],
                        values[f"smd_{estimand}.{row['covariate']}"],
                        8,
                    )

            matched = [rows[i] for i in result["matched_indices"]]
            close(
                binary_effect(rows, "treatment", "outcome_event")["risk_difference"]["estimate"],
                values["rd_unadjusted"],
                10,
            )
            close(
                binary_effect(matched, "treatment", "outcome_event")["risk_difference"]["estimate"],
                values["rd_matched"],
                10,
            )
            weights = compute_weights(rows, "treatment", model["ps"], estimand="ate")
            close(
                binary_effect(
                    rows, "treatment", "outcome_event", weights=weights["weights"]
                )["risk_difference"]["estimate"],
                values["rd_iptw"],
                9,
            )
            close(
                continuous_effect(rows, "treatment", "outcome_los")["mean_difference"]["estimate"],
                values["md_unadjusted"],
                9,
            )
            close(
                continuous_effect(matched, "treatment", "outcome_los")["mean_difference"][
                    "estimate"
                ],
                values["md_matched"],
                9,
            )


class JikeyanUrlTest(unittest.TestCase):
    """Every jikeyan.cn link in the repository must exist in the local sitemap."""

    def _sitemap_urls(self) -> set[str]:
        candidates = []
        env_dir = os.environ.get("JIKEYAN_SITEMAP_DIR")
        if env_dir:
            candidates.append(Path(env_dir))
        candidates.append(Path("/Users/rex/code/astro_junshian/site-icon18/dist/jikeyan"))
        urls: set[str] = set()
        for directory in candidates:
            files = sorted(directory.glob("sitemap-*.xml"))
            if not files:
                continue
            for path in files:
                text = path.read_text(encoding="utf-8", errors="replace")
                urls.update(re.findall(r"<loc>([^<]+)</loc>", text))
            return urls
        return urls

    def test_all_links_exist_in_sitemap(self) -> None:
        sitemap = self._sitemap_urls()
        if not sitemap:
            self.skipTest("local jikeyan sitemap not available")
        pattern = re.compile(r"https://jikeyan\.cn/[A-Za-z0-9_./\-]*")
        found: set[str] = set()
        for path in ROOT.rglob("*"):
            if path.is_dir() or ".git" in path.parts:
                continue
            if path.suffix.lower() not in {".md", ".py", ".toml", ".cff", ".yml", ".yaml", ".r", ".txt"}:
                continue
            found.update(pattern.findall(path.read_text(encoding="utf-8", errors="replace")))
        self.assertGreaterEqual(len(found), 30, f"too few links discovered: {sorted(found)}")
        missing = sorted(
            url for url in found if url.rstrip("/") + "/" not in sitemap and url not in sitemap
        )
        self.assertEqual(missing, [], f"links absent from sitemap: {missing}")


class ComplianceTest(unittest.TestCase):
    BANNED = [
        r"impact\s+factor\s*[:=]?\s*\d",
        r"\bJCR\b",
        r"中科院",
        r"sci-?hub",
        r"zotero",
        r"\bsalary\b",
        r"工资",
        r"薪资",
        r"真实患者",
        r"患者姓名",
        r"病历号",
        r"身份证号",
        r"医院官方",
        r"官方背书",
        r"诊断建议",
        r"治疗建议",
        r"推荐治疗",
        r"付费墙",
        r"绕过付费",
    ]

    def test_no_banned_phrases(self) -> None:
        pattern = re.compile("|".join(self.BANNED), re.IGNORECASE)
        hits = []
        for path in ROOT.rglob("*"):
            if path.is_dir() or ".git" in path.parts or path.name == Path(__file__).name:
                continue
            if path.suffix.lower() not in {".md", ".py", ".toml", ".cff", ".yml", ".yaml", ".r", ".txt", ".csv"}:
                continue
            for number, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                if pattern.search(line):
                    hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:120]}")
        self.assertEqual(hits, [], "compliance violations:\n" + "\n".join(hits))

    def test_synthetic_data_marker_and_columns(self) -> None:
        text = DATASET.read_text(encoding="utf-8")
        self.assertIn("synthetic_demo_only", text)
        rows = load_rows(DATASET)
        self.assertEqual(len(rows), 300)
        self.assertEqual(
            set(rows[0]),
            {
                "subject_id",
                "treatment",
                "age",
                "biomarker",
                "hypertension",
                "diabetes",
                "ckd",
                "outcome_event",
                "outcome_los",
            },
        )
        self.assertTrue(all(row["subject_id"].startswith("SYN-PSM-") for row in rows))
        self.assertEqual(sum(int(float(r["treatment"])) for r in rows), 116)

    def test_disclaimer_present(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
        self.assertIn("not medical diagnosis", readme)
        self.assertIn("synthetic", readme)

    def test_zero_runtime_dependencies(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("dependencies = []", text)
        self.assertIn('psm-calc = "psm_calc.cli:main"', text)
        self.assertIn('requires-python = ">=3.10"', text)


if __name__ == "__main__":
    unittest.main()
