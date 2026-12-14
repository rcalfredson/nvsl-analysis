import ast
import json
import shlex
from pathlib import Path

from src.exporting import manuscript_hybrid_runner as runner
from src.utils.tracking_selection import sha256
from scripts.manuscript_plot_observer import TARGETS


def test_shared_stage_ignores_recipe_specific_output_paths():
    def plan(prefix):
        source = f'exports/{prefix}_source.csv'
        return runner._stage_paths(
            dict(archive_source=source, archive_output=f'exports/{prefix}_archive.csv',
                 learning_stats_output=f'exports/{prefix}_stats.csv'),
            ['python', 'analyze.py', '-v', '/test/video.avi:1|/test/other.avi',
             '-f', '0|0-1', '--cross-experiment-sli-export', source],
        )

    left, right = plan('fig4'), plan('ed16')
    assert left[:2] == right[:2]
    assert set(left[2]) != set(right[2])
    assert set(left[2].values()) == set(right[2].values())
    assert runner._selectors(left[0]) == [
        dict(group=0, video='/test/video.avi', flies=[1]),
        dict(group=1, video='/test/other.avi', flies=[0, 1]),
    ]


def test_stage_reuse_requires_completion_and_intact_artifacts(tmp_path):
    attempt = tmp_path / 'attempt-first'
    attempt.mkdir()
    artifact = attempt / 'archive.csv'
    artifact.write_text('data')
    assert runner._cached_record(tmp_path) is None

    (tmp_path / 'complete.json').write_text(json.dumps(dict(
        attempt=attempt.name, outputs={artifact.name: sha256(artifact)},
    )))
    assert runner._cached_record(tmp_path) == attempt
    artifact.write_text('partial')
    assert runner._cached_record(tmp_path) is None


def test_notebook_references_share_four_stage_definitions():
    root = Path(__file__).resolve().parents[1]
    recipes = runner.notebook_recipes(root)

    def commands(recipe):
        return {
            tuple(runner._stage_paths(stage, shlex.split(stage['command']))[0])
            for stage in recipe['analysis_stages']
        }

    fig4 = commands(recipes['4i-data'])
    ed16 = commands(recipes['ED16j-data'])
    assert len(fig4) == 4
    assert len(ed16) == 8
    assert fig4 < ed16


def test_plot_observers_have_one_aggregation_point_per_producer():
    root = Path(__file__).resolve().parents[1]
    for (filename, function), (anchor, _) in TARGETS.items():
        path = next(p for base in (root, root / 'src/plotting', root / 'src/exporting')
                    if (p := base / filename).is_file())
        text = path.read_text()
        producer, = (node for node in ast.walk(ast.parse(text))
                     if isinstance(node, ast.FunctionDef) and node.name == function)
        lines = text.splitlines()[producer.lineno - 1:producer.end_lineno]
        assert [line.strip() for line in lines].count(anchor) == 1
