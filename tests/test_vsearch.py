"""Fast tests with a fake encoder: no model download, no footage."""
import json

import cv2
import numpy as np
import pytest

from vsearch.contact_sheet import make_contact_sheet
from vsearch.encoder import clean_query, main_event, split_order
from vsearch.index import Index, build_index
from vsearch.search import level_scores, load_queries, order_scores, score_frames, search_one
from vsearch.video import list_videos, read_frame, sample_frames
from vsearch.views import context_box, crop_resized, has_changed, thumbnail, tile_boxes, view_levels

COLOURS = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0)}  # BGR


class ColourEncoder:
    """Embeds an image as its mean RGB and a text as the colour it names."""

    model_id, revision, device, image_size = "fake", None, "cpu", 32

    def encode_images(self, images):
        v = np.stack([i.reshape(-1, 3).mean(0) for i in images]).astype(np.float32) + 1e-3
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def encode_texts(self, texts):
        return np.stack([np.array(next(c for n, c in COLOURS.items() if n in t)[::-1], np.float32) / 255 for t in texts])


def write_video(path, colours, fps=10, size=(192, 108)):
    """One second of each colour."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for name in colours:
        for _ in range(fps):
            writer.write(np.full((size[1], size[0], 3), COLOURS[name], np.uint8))
    writer.release()


@pytest.fixture
def videos(tmp_path):
    folder = tmp_path / "videos"
    folder.mkdir()
    write_video(folder / "A.mp4", ["red", "green"])
    write_video(folder / "B.mp4", ["red", "red", "blue"], size=(108, 192))  # portrait
    return folder


def test_sampling_keeps_clip_relative_times(videos):
    times = [t for t, _ in sample_frames(videos / "A.mp4", 2)]
    assert times == pytest.approx([0, 0.5, 1.0, 1.5], abs=0.06)


def test_sampling_above_native_rate_returns_each_frame_once(videos):
    times = [t for t, _ in sample_frames(videos / "A.mp4", 100)]
    assert len(times) == 20 and len(set(times)) == 20


def test_read_frame_returns_the_sampled_frame(videos):
    for t, frame in sample_frames(videos / "A.mp4", 3):
        assert np.array_equal(read_frame(videos / "A.mp4", round(t, 3)), frame)


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (640, 480), (500, 500)])
@pytest.mark.parametrize("rows", [1, 2, 3])
def test_tiles_are_square_inside_and_cover_the_frame(size, rows):
    width, height = size
    covered = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in tile_boxes(width, height, rows):
        assert x1 - x0 == y1 - y0 and x0 >= 0 and y0 >= 0 and x1 <= width and y1 <= height
        covered[y0:y1, x0:x1] = True
    assert covered[1:-1, 1:-1].all()


@pytest.mark.parametrize("rows, count", [(2, 8), (3, 18)])
def test_a_few_missing_pixel_rows_do_not_add_tiles(rows, count):
    """V4 is 1072 pixels high. Checkpoint 1 gave it 12 tiles where 1080 gave 8."""
    assert len(tile_boxes(1920, 1080, rows)) == len(tile_boxes(1920, 1072, rows)) == count


def test_no_tiles_leaves_the_whole_frame():
    assert view_levels(1920, 1080, []) == [[(0, 0, 1920, 1080)]]


def test_crop_is_rgb():
    assert crop_resized(np.full((40, 80, 3), COLOURS["red"], np.uint8), (0, 0, 80, 40), 16)[0, 0].tolist() == [255, 0, 0]


def test_index_round_trip_and_search_across_videos(videos, tmp_path):
    encoder = ColourEncoder()
    index = build_index(videos, encoder, fps=2, tile_rows=[1, 2], batch_size=7)
    index.save(tmp_path / "index")
    loaded = Index.load(tmp_path / "index")
    queries = [{"id": "g", "text": "Find green"}, {"id": "b", "text": "Show blue"}, {"id": 3, "text": "red"}]
    answers = [search_one(loaded, encoder, None, q, 0.5, 0, 0) for q in queries]
    assert [a["id"] for a in answers] == ["g", "b", 3]
    assert (answers[0]["video_id"], answers[1]["video_id"]) == ("A", "B")
    assert 0.9 < answers[0]["time_s"] < 2 and 1.9 < answers[1]["time_s"] < 3
    assert set(answers[0]) == {"id", "status", "video_id", "time_s", "score"}
    json.dumps(answers)
    assert answers == [search_one(index, encoder, None, q, 0.5, 0, 0) for q in queries]
    answers.append({"id": "none", "status": "NOT_FOUND"})
    queries.append({"id": "none", "text": "a zebra"})
    make_contact_sheet(videos, queries, answers, tmp_path / "sheet.jpg")
    assert (tmp_path / "sheet.jpg").stat().st_size > 1000


class FakeVerifier:
    """Says yes to crops of one colour and counts how often it is asked."""

    def __init__(self, colour, log_odds=5.0):
        self.rgb, self.log_odds, self.calls, self.sizes = COLOURS[colour][::-1], log_odds, 0, []

    def check(self, query, crops, size=448):
        self.calls += len(crops)
        self.sizes.append((len(crops), size))
        close = [np.abs(c.reshape(-1, 3).mean(0)[::-1] - self.rgb).max() < 40 for c in crops]
        return [self.log_odds if c else -5.0 for c in close]


def test_rejects_when_no_candidate_is_accepted(videos, tmp_path):
    build_index(videos, ColourEncoder(), fps=1, tile_rows=[2]).save(tmp_path / "index")
    index = Index.load(tmp_path / "index")
    query = {"id": "r", "text": "red"}
    nothing = FakeVerifier("green", log_odds=-1.0)
    assert search_one(index, ColourEncoder(), nothing, query, 0.5, 3, 0) == {"id": "r", "status": "NOT_FOUND"}
    assert nothing.calls == 3


def test_verifier_can_prefer_a_lower_ranked_candidate(videos):
    index = build_index(videos, ColourEncoder(), fps=1, tile_rows=[2])
    query = {"id": "r", "text": "red"}
    picky = FakeVerifier("blue")  # retrieval ranks blue frames below red ones
    answer = search_one(index, ColourEncoder(), picky, query, 0.5, 5, 0)
    assert (answer["status"], answer["video_id"]) == ("FOUND", "B") and answer["time_s"] > 1.9
    assert answer["score"] == pytest.approx(0.9933, abs=1e-3)


@pytest.mark.parametrize("box", [(0, 0, 432, 432), (1488, 648, 1920, 1080), (700, 300, 1132, 732)])
def test_context_box_grows_and_stays_inside(box):
    x0, y0, x1, y1 = context_box(box, 1920, 1080)
    assert x1 - x0 == y1 - y0 == 648 and 0 <= x0 and 0 <= y0 and x1 <= 1920 and y1 <= 1080
    assert x0 <= box[0] and y0 <= box[1] and x1 >= box[2] and y1 >= box[3]


def test_scores_blend_whole_frame_and_best_view():
    embeddings = np.array([[0.2], [0.8], [0.4], [0.3], [0.1]])
    index = Index(embeddings, np.array([0, 1, 1, 2, 3, 4]), ["A", "A"], np.array([0, 1]), {"A": [1, 2]}, {})
    query = np.array([1.0])
    assert level_scores(index, query).tolist() == [[0.2, 0.8], [0.4, 0.3]]
    assert score_frames(index, query, 0) == pytest.approx([0.2, 0.4])
    assert score_frames(index, query, 1) == pytest.approx([0.8, 0.4])
    assert score_frames(index, query, 0.5) == pytest.approx([0.5, 0.4])


def test_unchanged_views_are_encoded_once(videos):
    encoder = ColourEncoder()
    full = build_index(videos, encoder, fps=5, tile_rows=[2])
    reused = build_index(videos, encoder, fps=5, tile_rows=[2], reuse_threshold=12)
    assert full.meta["images_encoded"] == full.meta["views"] == reused.meta["views"]
    assert reused.meta["images_encoded"] < full.meta["images_encoded"] / 2
    for text in COLOURS:
        query = encoder.encode_texts([text])[0]
        assert score_frames(reused, query, 0.5) == pytest.approx(score_frames(full, query, 0.5), abs=0.02)


def test_reuse_notices_a_small_object_but_not_noise():
    """A cyclist-sized change must trigger encoding even when the rest of the tile is still."""
    rng = np.random.default_rng(0)
    still = np.full((224, 224, 3), 120, np.uint8)
    noisy = np.clip(still + rng.normal(0, 4, still.shape), 0, 255).astype(np.uint8)
    moved = still.copy()
    moved[100:116, 60:72] = 30
    assert not has_changed(thumbnail(noisy), thumbnail(still), 12)
    assert has_changed(thumbnail(moved), thumbnail(still), 12)


@pytest.mark.parametrize("raw, cleaned", [
    ("Find the indoor waiting area.", "the indoor waiting area"),
    ("Show me a white bus", "a white bus"),
    ("Find the moment when a man sits down.", "a man sits down"),
    ("A showroom with cars", "A showroom with cars"),
    ("Find", "Find"),
])
def test_clean_query(raw, cleaned):
    assert clean_query(raw) == cleaned


@pytest.mark.parametrize("text, main", [
    ("a man sits down after the bus leaves", "a man sits down"),
    ("a man sits down, just before the bus leaves", "a man sits down"),
    ("After the bus leaves, show a man sitting", "a man sitting"),
    ("a white bus in a parking lot", "a white bus in a parking lot"),
    ("people before noon", "people before noon"),  # too little left to search for
])
def test_main_event(text, main):
    assert main_event(text) == main


def test_bad_inputs_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_videos(tmp_path)
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path)
    (tmp_path / "q.json").write_text('[{"id": "x"}]')
    with pytest.raises(ValueError):
        load_queries(tmp_path / "q.json")
    (tmp_path / "bad.mp4").write_text("not a video")
    with pytest.raises(ValueError):
        build_index(tmp_path, ColourEncoder(), 1, [])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("a man sits after the bus leaves", ("a man sits", "after", "the bus leaves")),
        ("the bus passing the lift, before the cyclist appears", ("the bus passing the lift", "before", "the cyclist appears")),
        ("After the bus leaves, show a man walking", ("a man walking", "after", "the bus leaves")),
        ("a man walking away", ("a man walking away", None, None)),
    ],
)
def test_split_order(text, expected):
    assert split_order(text) == expected


class _Timeline:
    """Two videos of five frames, stored in reverse to check that time decides, not storage."""

    video_ids = ["A"] * 5 + ["B"] * 5
    times = np.array([4.0, 3, 2, 1, 0] * 2)


def test_order_picks_the_right_side_of_the_reference_event():
    # The main event fits A at 0 s and 4 s equally well; the reference happens at 2 s
    main = np.array([0.2, 0, 0, 0, 0.2] + [0.0] * 5)
    reference = np.array([0, 0, 0.2, 0, 0] + [0.0] * 5)
    after = order_scores(_Timeline, main, reference, "after")
    before = order_scores(_Timeline, main, reference, "before")
    assert _Timeline.times[after.argmax()] == 4 and after.argmax() < 5
    assert _Timeline.times[before.argmax()] == 0 and before.argmax() < 5
    assert after[4] == -np.inf and before[0] == -np.inf


def test_order_uses_only_the_same_video():
    main = np.array([0.2, 0, 0, 0, 0] + [0.2, 0, 0, 0, 0])
    reference = np.array([0, 0, 0, 0, 0] + [0, 0, 0.2, 0, 0])
    assert order_scores(_Timeline, main, reference, "after").argmax() == 5


def test_preview_looks_at_all_candidates_but_checks_one_at_full_size(videos):
    index = build_index(videos, ColourEncoder(), fps=1, tile_rows=[2])
    query, picky = {"id": "r", "text": "red"}, FakeVerifier("blue")
    with_preview = search_one(index, ColourEncoder(), picky, query, 0.5, 5, 0, preview_size=256)
    assert picky.sizes == [(3, 256), (1, 448)]
    assert with_preview == search_one(index, ColourEncoder(), FakeVerifier("blue"), query, 0.5, 5, 0)
