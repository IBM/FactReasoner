# coding=utf-8
# Copyright 2023-present the International Business Machines.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for fact_reasoner.runner.FactualityRunner (offline)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from fact_reasoner import runner as runner_mod
from fact_reasoner.runner import FactualityRunner, _run_build


class TestRunBuild:
    def test_sync_build_called_directly(self):
        obj = MagicMock()
        obj.build.return_value = None  # sync
        _run_build(obj, has_atoms=True)
        obj.build.assert_called_once_with(has_atoms=True)

    def test_async_build_is_awaited(self):
        # A coroutine build (like FactReasoner) must be run via asyncio.run.
        awaited = {}

        async def _coro(**kwargs):
            awaited["ran"] = kwargs

        obj = MagicMock()
        obj.build.side_effect = lambda **kw: _coro(**kw)
        _run_build(obj, query="q", response="r")
        assert awaited["ran"] == {"query": "q", "response": "r"}


class TestConstruction:
    def test_unknown_pipeline_raises(self):
        with pytest.raises(ValueError, match="Unknown pipeline"):
            FactualityRunner(MagicMock(), pipeline="bogus")

    def test_factreasoner_requires_merlin(self):
        with pytest.raises(ValueError, match="requires a merlin_path"):
            FactualityRunner(MagicMock(), pipeline="factreasoner")

    def test_baseline_needs_no_merlin(self):
        # Should construct fine without merlin_path.
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.pipeline == "factscore"

    def test_atomizer_backend_uses_the_adapter(self):
        from fact_reasoner.core.atomizer import Atomizer
        from fact_reasoner.core.atomizer_reviser import AtomizerReviser

        adapter_backend = MagicMock()
        r = FactualityRunner(
            MagicMock(), pipeline="factscore", atomizer_backend=adapter_backend
        )
        assert isinstance(r.atom_extractor, AtomizerReviser)
        assert r.atom_extractor.backend is adapter_backend
        plain = FactualityRunner(MagicMock(), pipeline="factscore")
        assert isinstance(plain.atom_extractor, Atomizer)

    def test_nli_backend_uses_the_adapter_with_the_same_method(self):
        from fact_reasoner.core.nli import NLIAdapterExtractor

        main, adapter_backend = MagicMock(), MagicMock()
        r = FactualityRunner(
            main,
            pipeline="factscore",
            nli_method="simbauq",
            nli_backend=adapter_backend,
        )
        assert isinstance(r.nli_extractor, NLIAdapterExtractor)
        assert r.nli_extractor.backend is adapter_backend
        assert r.nli_extractor.method == "simbauq"
        # Everything else stays on the main backend.
        assert r.context_summarizer.backend is main
        plain = FactualityRunner(MagicMock(), pipeline="factscore")
        assert type(plain.nli_extractor).__name__ == "NLIExtractor"

    def test_default_nli_method_is_logprobs(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.nli_method == "logprobs"
        assert r.nli_extractor.method == "logprobs"

    def test_nli_method_threaded_to_extractor(self):
        # The runner must forward nli_method (+ similarity metric) to NLIExtractor.
        captured = {}

        class _FakeNLIExtractor:
            def __init__(self, backend, **kw):
                captured.update(kw)
                self.method = kw.get("nli_method")

        with patch.object(runner_mod, "NLIExtractor", _FakeNLIExtractor):
            FactualityRunner(
                MagicMock(),
                pipeline="factscore",
                nli_method="simbauq",
                nli_similarity_metric="jaccard",
            )

        assert captured["nli_method"] == "simbauq"
        assert captured["simbauq_similarity_metric"] == "jaccard"

    def test_unknown_version_raises(self):
        with pytest.raises(ValueError, match="Unknown pipeline_version"):
            FactualityRunner(MagicMock(), pipeline="factscore", pipeline_version="v9")

    @pytest.mark.parametrize("version", ["v1", "v2", "v3"])
    def test_published_versions_use_the_faithful_config(self, version):
        """v1/v2/v3 reproduce the original behavior with nli_mode="all_pairs".

        The default is "fast", so the published numbers need the explicit mode.
        """
        r = FactualityRunner(
            MagicMock(),
            pipeline="factscore",
            pipeline_version=version,
            nli_mode="all_pairs",
        )
        assert r.nli_mode == "all_pairs"
        assert r.nli_pair_config.is_faithful
        assert r.nli_pair_config.policy == "all_pairs"

    @pytest.mark.parametrize("version", ["v1", "v2", "v3"])
    def test_fast_mode_enables_prefiltering(self, version):
        """`fast` applies the provenance preset on top of any version."""
        r = FactualityRunner(
            MagicMock(),
            pipeline="factscore",
            pipeline_version=version,
            nli_mode="fast",
        )
        assert not r.nli_pair_config.is_faithful
        assert r.nli_pair_config.policy == "provenance"

    def test_unknown_nli_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown nli_mode"):
            FactualityRunner(MagicMock(), pipeline="factscore", nli_mode="bogus")

    def test_default_nli_mode_is_fast(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.nli_mode == "fast"
        assert not r.nli_pair_config.is_faithful
        assert r.nli_pair_config.policy == "provenance"

    @pytest.mark.parametrize("version", ["v2-cheap", "v3-cheap"])
    def test_cheap_version_names_are_rejected(self, version):
        """The `-cheap` versions were replaced by the orthogonal nli_mode axis.

        Pinned deliberately: re-adding them as aliases would resurrect the
        partial cross-product this refactor removed.
        """
        with pytest.raises(ValueError, match="Unknown pipeline_version"):
            FactualityRunner(
                MagicMock(), pipeline="factscore", pipeline_version=version
            )

    def test_nli_mode_is_orthogonal_to_version(self):
        """Every (version, mode) pair is expressible, and the two do not interact."""
        for version in ("v1", "v2", "v3"):
            for mode in ("all_pairs", "fast"):
                r = FactualityRunner(
                    MagicMock(),
                    pipeline="factscore",
                    pipeline_version=version,
                    nli_mode=mode,
                )
                # The mode decides the pair config...
                assert r.nli_pair_config.is_faithful is (mode == "all_pairs")
                # ...and the version alone decides the graph shape.
                assert (
                    runner_mod._FR_VERSIONS[version]
                    == runner_mod._FR_VERSIONS[r.pipeline_version]
                )

    def test_version_table_phase_flags(self):
        """Only v3 mines context-context; only v1 is per-atom."""
        assert runner_mod._FR_VERSIONS["v1"][3] is True  # contexts_per_atom_only
        assert runner_mod._FR_VERSIONS["v2"][1] is False  # rel_context_context
        assert runner_mod._FR_VERSIONS["v3"][1] is True
        # rel_atom_context is on for every version.
        assert all(tup[0] is True for tup in runner_mod._FR_VERSIONS.values())
        # The table carries graph flags only -- the NLI preset moved to nli_mode.
        assert all(len(tup) == 4 for tup in runner_mod._FR_VERSIONS.values())
        assert set(runner_mod._FR_VERSIONS) == {"v1", "v2", "v3"}

    def test_explicit_policy_overrides_the_nli_mode_preset(self):
        r = FactualityRunner(
            MagicMock(),
            pipeline="factscore",
            pipeline_version="v3",
            nli_mode="all_pairs",
            nli_pair_policy="gated",
            nli_gate_threshold=0.4,
        )
        assert r.nli_pair_config.policy == "gated"
        assert r.nli_pair_config.gate_threshold == 0.4

    def test_explicit_policy_overrides_fast_mode(self):
        """An explicit policy wins over `fast`, but its other knobs survive."""
        r = FactualityRunner(
            MagicMock(),
            pipeline="factscore",
            nli_mode="fast",
            nli_pair_policy="all_pairs",
        )
        assert r.nli_pair_config.policy == "all_pairs"
        # Still not faithful: the preset's dedup/cascade knobs are untouched.
        assert r.nli_pair_config.dedup_near_duplicates is True
        assert not r.nli_pair_config.is_faithful

    def test_partial_override_keeps_other_preset_values(self):
        r = FactualityRunner(
            MagicMock(),
            pipeline="factscore",
            pipeline_version="v3",
            nli_mode="fast",
            nli_gate_threshold=0.5,
        )
        assert r.nli_pair_config.gate_threshold == 0.5
        # Untouched knobs still come from the preset. `fast` must map to the whole
        # provenance PRESET, not the bare `policy="provenance"` -- which would
        # leave the cascade off and fail this assertion.
        assert r.nli_pair_config.policy == "provenance"
        assert r.nli_pair_config.ctx_ctx_single_direction_cascade is True

    def test_cache_dir_defaults_to_none(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.nli_cache_dir is None

    @pytest.mark.parametrize("pipeline", ["factscore", "veriscore", "factverify"])
    def test_make_pipeline_wires_backend_and_progress(self, pipeline):
        # Regression: every baseline must be constructed with the runner's
        # backend (factverify previously omitted it -> TypeError) and receive the
        # universal show_progress flag.
        backend = MagicMock()
        backend.model_id = "test-model"
        r = FactualityRunner(backend, pipeline=pipeline, show_progress=True)
        pipeline_obj = r._make_pipeline(MagicMock())
        assert pipeline_obj.backend is backend
        assert pipeline_obj.show_progress is True

    def test_show_progress_defaults_false_and_reaches_components(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.show_progress is False
        assert r.nli_extractor.show_progress is False
        assert r.context_summarizer.show_progress is False

    def test_show_progress_forwarded_to_nli_and_summarizer(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore", show_progress=True)
        assert r.nli_extractor.show_progress is True
        assert r.context_summarizer.show_progress is True

    def test_raise_errors_defaults_false_on_the_four_stages(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.raise_errors is False
        assert r.atom_extractor.raise_errors is False
        assert r.atom_reviser.raise_errors is False
        assert r.nli_extractor.raise_errors is False
        assert r.context_summarizer.raise_errors is False

    @pytest.mark.parametrize("adapters", [False, True])
    def test_raise_errors_forwarded_to_the_four_stages(self, adapters):
        kwargs = {}
        if adapters:
            kwargs = {"atomizer_backend": MagicMock(), "nli_backend": MagicMock()}
        r = FactualityRunner(
            MagicMock(), pipeline="factscore", raise_errors=True, **kwargs
        )
        assert r.atom_extractor.raise_errors is True
        assert r.atom_reviser.raise_errors is True
        assert r.nli_extractor.raise_errors is True
        assert r.context_summarizer.raise_errors is True


class TestContextRetrieverWiring:
    def test_wraps_a_retriever(self):
        # Guards the fix: ContextRetriever must WRAP a SourceRetriever, and the
        # SourceRetriever must carry the service_type/top_k.
        r = FactualityRunner(MagicMock(), pipeline="factscore", service_type="google")
        captured = {}

        class _FakeSourceRetriever:
            def __init__(self, **kw):
                captured["retriever_kwargs"] = kw

        class _FakeContextRetriever:
            def __init__(self, **kw):
                captured["ctx_kwargs"] = kw

        with (
            patch.object(runner_mod, "SourceRetriever", _FakeSourceRetriever),
            patch.object(runner_mod, "ContextRetriever", _FakeContextRetriever),
            patch.object(runner_mod, "QueryBuilder"),
        ):
            r._build_context_retriever()

        assert captured["retriever_kwargs"]["service_type"] == "google"
        assert captured["retriever_kwargs"]["top_k"] == 3
        # ContextRetriever wraps the SourceRetriever instance.
        assert "retriever" in captured["ctx_kwargs"]
        assert isinstance(captured["ctx_kwargs"]["retriever"], _FakeSourceRetriever)
        assert captured["ctx_kwargs"]["raise_errors"] is False

    def test_raise_errors_forwarded_to_the_context_retriever(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore", raise_errors=True)
        with (
            patch.object(runner_mod, "SourceRetriever"),
            patch.object(runner_mod, "QueryBuilder"),
        ):
            assert r._build_context_retriever().raise_errors is True


class TestAssessSingle:
    def _runner(self, pipeline="factscore"):
        kwargs = {"pipeline": pipeline}
        if pipeline == "factreasoner":
            kwargs["merlin_path"] = "/fake/merlin"
        return FactualityRunner(MagicMock(), **kwargs)

    def test_assess_builds_with_has_atoms_false_and_returns_dict(self):
        r = self._runner("factscore")
        fake_pipe = MagicMock()
        fake_pipe.build.return_value = None
        fake_pipe.score.return_value = {"factuality_score": 0.5}

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", return_value=fake_pipe),
        ):
            out = r.assess("q", "resp", topic="t")

        # single mode generates atoms/contexts from scratch.
        _, build_kwargs = fake_pipe.build.call_args
        assert build_kwargs["has_atoms"] is False
        assert build_kwargs["has_contexts"] is False
        assert build_kwargs["revise_atoms"] is True
        assert out == {"factuality_score": 0.5}

    def test_assess_normalizes_factreasoner_tuple(self):
        r = self._runner("factreasoner")
        fake_pipe = MagicMock()
        fake_pipe.build.return_value = None
        # FactReasoner.score returns (results, marginals).
        fake_pipe.score.return_value = ({"factuality_score": 0.9}, [{"variable": "a0"}])

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", return_value=fake_pipe),
        ):
            out = r.assess("q", "resp")
        assert out == {"factuality_score": 0.9}

    def test_assess_writes_json_when_output_file(self, tmp_path):
        r = self._runner("factscore")
        fake_pipe = MagicMock()
        fake_pipe.build.return_value = None
        fake_pipe.score.return_value = {"factuality_score": 0.7}
        out_file = tmp_path / "res.json"

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", return_value=fake_pipe),
        ):
            r.assess("q", "resp", output_file=str(out_file))

        assert json.loads(out_file.read_text()) == {"factuality_score": 0.7}


class TestAssessFile:
    def test_file_mode_builds_with_has_atoms_true_and_writes_jsonl(self, tmp_path):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        data = [{"input": "q1", "output": "o1", "atoms": [], "contexts": []}]
        input_file = tmp_path / "in.jsonl"
        input_file.write_text("\n".join(json.dumps(d) for d in data))
        out_dir = tmp_path / "out"

        fake_pipe = MagicMock()
        fake_pipe.build.return_value = None
        fake_pipe.score.return_value = {"input": "q1", "factuality_score": 0.4}

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", return_value=fake_pipe),
        ):
            results = r.assess_file(
                str(input_file), str(out_dir), dataset_name="d", model_id="m"
            )

        # file mode uses precomputed atoms/contexts.
        _, build_kwargs = fake_pipe.build.call_args
        assert build_kwargs["has_atoms"] is True
        assert build_kwargs["has_contexts"] is True
        assert len(results) == 1
        assert results[0]["model_name"] == "m"
        # An output jsonl was written.
        written = list(out_dir.glob("*.jsonl"))
        assert len(written) == 1


class TestAssessFileConcurrency:
    """item_concurrency > 1: items overlap, results keep input order."""

    @staticmethod
    def _dataset(tmp_path, n):
        data = [{"input": f"q{i}", "output": "o", "atoms": [], "contexts": []} for i in range(n)]
        path = tmp_path / "in.jsonl"
        path.write_text("\n".join(json.dumps(d) for d in data))
        return path

    def test_items_overlap_and_keep_input_order(self, tmp_path):
        import threading
        import time

        r = FactualityRunner(MagicMock(), pipeline="factscore", item_concurrency=4)
        in_flight, peak, lock = [0], [0], threading.Lock()

        def make_pipeline(_retriever):
            pipe = MagicMock()
            state = {}
            pipe.from_dict_with_contexts.side_effect = lambda d: state.update(d)

            def build(**_):
                with lock:
                    in_flight[0] += 1
                    peak[0] = max(peak[0], in_flight[0])
                # Later items finish first, so order must come from the runner.
                time.sleep(0.05 * (10 - int(state["input"][1:])) / 10)
                with lock:
                    in_flight[0] -= 1

            pipe.build.side_effect = build
            pipe.score.side_effect = lambda: {"input": state["input"]}
            return pipe

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", side_effect=make_pipeline),
        ):
            results = r.assess_file(
                str(self._dataset(tmp_path, 8)), str(tmp_path / "out"),
                dataset_name="d", model_id="m",
            )

        assert [res["input"] for res in results] == [f"q{i}" for i in range(8)]
        assert peak[0] > 1
        lines = next((tmp_path / "out").glob("*.jsonl")).read_text().splitlines()
        assert [json.loads(line)["input"] for line in lines] == [f"q{i}" for i in range(8)]

    def test_resume_skips_done_inputs(self, tmp_path):
        r = FactualityRunner(MagicMock(), pipeline="factscore", item_concurrency=2)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "eval_factscore_google_d_m.jsonl").write_text(
            json.dumps({"input": "q0"}) + "\n"
        )
        seen = []

        def make_pipeline(_retriever):
            pipe = MagicMock()
            pipe.from_dict_with_contexts.side_effect = lambda d: seen.append(d["input"])
            pipe.score.return_value = {"input": "x"}
            return pipe

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", side_effect=make_pipeline),
        ):
            results = r.assess_file(
                str(self._dataset(tmp_path, 3)), str(out_dir), dataset_name="d", model_id="m"
            )
        assert sorted(seen) == ["q1", "q2"]
        assert len(results) == 3

    def test_rejects_non_positive(self):
        with pytest.raises(ValueError, match="item_concurrency"):
            FactualityRunner(MagicMock(), pipeline="factscore", item_concurrency=0)


class TestClientCacheSizing:
    def test_item_concurrency_widens_mellea_client_cache(self):
        from mellea.helpers.async_helpers import ClientCache

        backend = MagicMock()
        backend._client_cache = ClientCache(2)
        FactualityRunner(backend, pipeline="factscore", item_concurrency=8)
        assert backend._client_cache.capacity == 18

    def test_sequential_runs_leave_it_alone(self):
        from mellea.helpers.async_helpers import ClientCache

        backend = MagicMock()
        backend._client_cache = ClientCache(2)
        FactualityRunner(backend, pipeline="factscore")
        assert backend._client_cache.capacity == 2

    def test_concurrent_loops_keep_their_clients(self):
        """The failure seen on the GPU node: N loops share a backend's cache."""
        import asyncio
        import threading

        from mellea.helpers.async_helpers import ClientCache

        backend = MagicMock()
        backend._client_cache = ClientCache(2, aclose=lambda c: c.aclose())
        FactualityRunner(backend, pipeline="factscore", item_concurrency=8)
        closed, barrier = [], threading.Barrier(8)

        class Client:
            async def aclose(self):
                closed.append(self)

        def item():
            async def work():
                c = backend._client_cache.get_or_create(asyncio.get_running_loop(), Client)
                await asyncio.sleep(0)
                barrier.wait()  # every loop holds its client at once
                return c

            return asyncio.run(work())

        threads = [threading.Thread(target=item) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert closed == []


class TestLoopClientRelease:
    """A finished item's client is closed on its own loop, not after it ends."""

    def test_client_closed_before_loop_ends(self):
        import asyncio

        from mellea.helpers.async_helpers import ClientCache

        from fact_reasoner.runner import _run_build

        closed_on = []

        class Client:
            async def aclose(self):
                closed_on.append(asyncio.get_running_loop().is_closed())

        backend = MagicMock()
        backend._client_cache = ClientCache(2, aclose=lambda c: c.aclose())

        class Pipe:
            async def build(self, **_):
                backend._client_cache.get_or_create(asyncio.get_running_loop(), Client)

        _run_build(Pipe(), release_clients_of=(backend,))
        assert closed_on == [False]  # closed while its loop was still running
        assert backend._client_cache.current_size() == 0

    def test_released_even_if_build_raises(self):
        import asyncio

        from mellea.helpers.async_helpers import ClientCache

        from fact_reasoner.runner import _run_build

        backend = MagicMock()
        backend._client_cache = ClientCache(2, aclose=lambda c: c.aclose())

        class Client:
            async def aclose(self):
                pass

        class Pipe:
            async def build(self, **_):
                backend._client_cache.get_or_create(asyncio.get_running_loop(), Client)
                raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            _run_build(Pipe(), release_clients_of=(backend,))
        assert backend._client_cache.current_size() == 0

    def test_non_mellea_backends_are_skipped(self):
        from fact_reasoner.runner import _run_build

        class Pipe:
            async def build(self, **_):
                return None

        _run_build(Pipe(), release_clients_of=(object(), MagicMock()))


class TestTimingReport:
    def test_report_written_with_server_and_stage_rows(self, tmp_path):
        from fact_reasoner.runner import format_timing_report
        from fact_reasoner.utils import set_throttle

        class Backend:
            pass

        llm, nli = Backend(), Backend()
        set_throttle(llm, max_concurrency=8)
        set_throttle(nli, max_concurrency=8)
        r = FactualityRunner(llm, pipeline="factscore")
        r.nli_extractor = MagicMock(backend=nli)
        data = [{"input": f"q{i}", "output": "o", "atoms": [], "contexts": []} for i in range(2)]
        path = tmp_path / "in.jsonl"
        path.write_text("\n".join(json.dumps(d) for d in data))

        def make_pipeline(_):
            pipe = MagicMock()
            pipe.timing = {"nli_relation_extraction": 1.5}
            pipe.score.return_value = {
                "elapsed_time": 2.0,
                "nli_stats": {"totals": {"llm_calls": 10}},
            }
            return pipe

        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", side_effect=make_pipeline),
        ):
            r.assess_file(str(path), str(tmp_path / "out"), dataset_name="d", model_id="m")

        report = json.loads(next((tmp_path / "out").glob("timing_*.json")).read_text())
        assert report["items"] == 2
        assert report["nli_pairs"] == 20
        assert set(report["servers"]) == {"llm", "nli"}
        assert report["stage_sums_s"]["nli_relation_extraction"] == 3.0
        assert "score" in report["stage_sums_s"]
        assert report["llm_nli_overlap_s"] == 0.0
        text = format_timing_report(report)
        assert "nli busy" in text and "20 pairs" in text


class TestRetrieveContexts:
    def _run(self, tmp_path, retrieve):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        item = {
            "input": "q", "output": "o",
            "atoms": [{"id": "a0", "text": "t", "original": "t", "label": "S",
                       "contexts": ["c0"]}],
            "contexts": [{"id": "c0", "title": "T", "text": "stored"}],
        }
        path = tmp_path / "in.jsonl"
        path.write_text(json.dumps(item))
        pipe = MagicMock()
        pipe.score.return_value = {"input": "q"}
        with (
            patch.object(r, "_build_context_retriever", return_value=MagicMock()),
            patch.object(r, "_make_pipeline", return_value=pipe),
        ):
            r.assess_file(str(path), str(tmp_path / "out"), dataset_name="d",
                          model_id="m", retrieve_contexts=retrieve)
        return pipe, next((tmp_path / "out").glob("eval_*.jsonl")).name

    def test_drops_stored_contexts_and_keeps_atoms(self, tmp_path):
        pipe, name = self._run(tmp_path, True)
        data = pipe.from_dict_with_contexts.call_args.args[0]
        assert data["contexts"] == []
        assert data["atoms"][0]["contexts"] == []
        assert data["atoms"][0]["label"] == "S"
        kwargs = pipe.build.call_args.kwargs
        assert kwargs["has_atoms"] is True and kwargs["has_contexts"] is False
        assert "-retrieved" in name

    def test_default_uses_stored_contexts(self, tmp_path):
        pipe, name = self._run(tmp_path, False)
        assert pipe.from_dict_with_contexts.call_args.args[0]["contexts"]
        assert pipe.build.call_args.kwargs["has_contexts"] is True
        assert "-retrieved" not in name


class TestReasoningForwarding:
    def test_default_is_off(self):
        r = FactualityRunner(MagicMock(), pipeline="factscore")
        assert r.atom_extractor.reasoning is False
        assert r.atom_reviser.reasoning is False

    @pytest.mark.parametrize("value", [False, True, None])
    @pytest.mark.parametrize("adapter", [False, True])
    def test_forwarded_to_atom_extractor_and_reviser(self, value, adapter):
        kwargs = {"atomizer_backend": MagicMock()} if adapter else {}
        r = FactualityRunner(
            MagicMock(), pipeline="factscore", reasoning=value, **kwargs
        )
        assert r.atom_extractor.reasoning is value
        assert r.atom_reviser.reasoning is value
