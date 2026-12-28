"""Fast tests with a fake encoder: no model download, no footage."""
import json

import cv2
import numpy as np
import pytest

from vsearch.contact_sheet import make_contact_sheet
from vsearch.encoder import clean_query, main_event
from vsearch.index import Index, build_index
from vsearch.search import load_queries, score_frames, search
from vsearch.video import list_videos, read_frame, sample_frames
from vsearch.views import crop_resized, frame_boxes, tile_boxes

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


def test_no_tiles_leaves_the_whole_frame():
    assert frame_boxes(1920, 1080, 0) == [(0, 0, 1920, 1080)]


def test_crop_is_rgb():
    assert crop_resized(np.full((40, 80, 3), COLOURS["red"], np.uint8), (0, 0, 80, 40), 16)[0, 0].tolist() == [255, 0, 0]


def test_index_round_trip_and_search_across_videos(videos, tmp_path):
    encoder = ColourEncoder()
    index = build_index(videos, encoder, fps=2, tile_rows=2, batch_size=7)
    index.save(tmp_path / "index")
    loaded = Index.load(tmp_path / "index")
    queries = [{"id": "g", "text": "Find green"}, {"id": "b", "text": "Show blue"}, {"id": 3, "text": "red"}]
    answers = search(loaded, encoder, queries, 0.5)
    assert [a["id"] for a in answers] == ["g", "b", 3]
    assert (answers[0]["video_id"], answers[1]["video_id"]) == ("A", "B")
    assert 0.9 < answers[0]["time_s"] < 2 and 1.9 < answers[1]["time_s"] < 3
    assert set(answers[0]) == {"id", "status", "video_id", "time_s", "score"}
    json.dumps(answers)
    assert answers == search(index, encoder, queries, 0.5)
    make_contact_sheet(videos, queries, answers, tmp_path / "sheet.jpg")
    assert (tmp_path / "sheet.jpg").stat().st_size > 1000


def test_scores_blend_whole_frame_and_best_view():
    index = Index(np.array([[0.2], [0.8], [0.4], [0.3], [0.1]]), ["A", "A"], np.array([0, 1]), np.array([2, 3]), {})
    query = np.array([1.0])
    assert score_frames(index, query, 0) == pytest.approx([0.2, 0.4])
    assert score_frames(index, query, 1) == pytest.approx([0.8, 0.4])
    assert score_frames(index, query, 0.5) == pytest.approx([0.5, 0.4])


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
        build_index(tmp_path, ColourEncoder(), 1, 0)
