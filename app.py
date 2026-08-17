from pathlib import Path
import tempfile

import pandas as pd
import plotly.express as px
import streamlit as st

from src.domain import DOMAIN_KEYS, load_domain
from src.intelligence import aggregate_events, attach_business_data, recommendations
from src.vision import DEFAULT_PROXY_CLASSES, YOLO_BASELINE_MODEL


def persist_uploaded_video(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return temp_file.name


def download_youtube_video(url: str) -> str:
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp belum terpasang. Jalankan `pip install -r requirements.txt`."
        ) from exc

    output_dir = Path(tempfile.mkdtemp(prefix="sightcommerce_yt_"))
    output_template = str(output_dir / "source.%(ext)s")

    download_attempts = [
        {
            "format": "best[ext=mp4]/best",
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
        },
        {
            "format": "bestvideo+bestaudio/best",
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
        },
        {
            "format": "best[ext=mp4]/best",
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            "cookiesfrombrowser": ("chrome",),
        },
        {
            "format": "best[ext=mp4]/best",
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            "cookiesfrombrowser": ("safari",),
        },
        {
            "format": "best[ext=mp4]/best",
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            "cookiesfrombrowser": ("firefox",),
        },
    ]

    last_error = None
    for attempt in download_attempts:
        ydl_opts = {
            "outtmpl": output_template,
            "merge_output_format": "mp4",
            "quiet": True,
            "noprogress": True,
            "retries": 3,
            "extractor_retries": 3,
            **attempt,
        }

        try:
            with YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                video_path = Path(ydl.prepare_filename(info))

            if not video_path.exists():
                candidates = sorted(output_dir.glob("source.*"))
                if candidates:
                    video_path = candidates[0]

            if video_path.exists():
                return str(video_path)
        except Exception as exc:
            last_error = exc

    detail = str(last_error) if last_error else "unknown error"
    if "403" in detail or "Forbidden" in detail:
        raise RuntimeError(
            "YouTube menolak unduhan video ini (HTTP 403). Aplikasi sudah mencoba mode publik dan cookie browser lokal. Coba video lain yang publik, atau update `yt-dlp` di environment aktif dengan `pip install -U yt-dlp`."
        ) from last_error

    raise RuntimeError(f"Gagal mengunduh video YouTube: {detail}") from last_error

st.set_page_config(page_title="SightCommerce AI", page_icon="👁️", layout="wide")

st.title("SightCommerce AI")
st.caption("Physical Commerce Intelligence — YOLO11n baseline, no fine-tuning")

with st.sidebar:
    st.header("Vision")
    st.text_input("Baseline model", YOLO_BASELINE_MODEL, disabled=True)
    st.caption("Pretrained YOLO11n + ByteTrack")

    st.header("Deployment")
    label = st.selectbox("Business type", list(DOMAIN_KEYS.keys()))
    key = DOMAIN_KEYS[label]
    cfg = load_domain(key)

    st.info(
        f"**{cfg.name}**\n\n"
        f"Zone type: {cfg.zone_name}\n\n"
        f"Primary metric: {cfg.metrics.get('primary', '-')}"
    )

    st.header("Product / Display zone")
    zone_mode = st.radio("Zone mode", ["Manual ROI", "Auto-infer from traffic", "COCO proxy object", "Custom shelf model"], index=0)
    st.caption("COCO bawaan YOLO tidak punya kelas `shelf/display`. Untuk shelf sungguhan, gunakan model custom yang dilatih dengan kelas `shelf`.")
    zone_proxy_class = "refrigerator"
    zone_custom_model = ""
    zone_custom_class = "shelf"
    if zone_mode == "COCO proxy object":
        zone_proxy_class = st.selectbox("Proxy class", DEFAULT_PROXY_CLASSES, index=0)
    elif zone_mode == "Custom shelf model":
        zone_custom_model = st.text_input(
            "Custom model path",
            value="runs/segment/shelf/weights/best.pt",
            help="Path ke model deteksi atau segmentasi shelf hasil training, misalnya best.pt atau best-seg.pt.",
        ).strip()
        zone_custom_class = st.text_input(
            "Shelf class name",
            value="shelf",
            help="Nama kelas shelf di model custom Anda.",
        ).strip() or "shelf"
    zone_scale_x = st.slider("Zone width scale", 0.5, 1.5, 0.8, 0.05)
    zone_scale_y = st.slider("Zone height scale", 0.5, 1.5, 0.8, 0.05)
    x1 = st.slider("x1", 0.0, 0.9, 0.45, 0.01)
    y1 = st.slider("y1", 0.0, 0.9, 0.20, 0.01)
    x2 = st.slider("x2", 0.1, 1.0, 0.95, 0.01)
    y2 = st.slider("y2", 0.1, 1.0, 0.95, 0.01)
    zone = (min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2))

tab_dash, tab_video, tab_arch = st.tabs(["Dashboard", "Video Analyzer", "Architecture"])

with tab_dash:
    st.subheader(f"{cfg.name} Intelligence")

    demo = [
        {"timestamp_s":1,"track_id":1,"zone_id":"zone_a","event_type":"EXPOSED","dwell_s":0,"confidence":1.0},
        {"timestamp_s":2,"track_id":1,"zone_id":"zone_a","event_type":"APPROACHED","dwell_s":0,"confidence":0.85},
        {"timestamp_s":6,"track_id":1,"zone_id":"zone_a","event_type":"DWELL","dwell_s":4,"confidence":0.95},
        {"timestamp_s":6,"track_id":1,"zone_id":"zone_a","event_type":"INTERACTED_PROXY","dwell_s":4,"confidence":0.60},
        {"timestamp_s":12,"track_id":1,"zone_id":"zone_a","event_type":"DEEP_DWELL","dwell_s":10,"confidence":0.90},
        {"timestamp_s":3,"track_id":2,"zone_id":"zone_a","event_type":"EXPOSED","dwell_s":0,"confidence":1.0},
        {"timestamp_s":4,"track_id":2,"zone_id":"zone_a","event_type":"APPROACHED","dwell_s":0,"confidence":0.85},
        {"timestamp_s":9,"track_id":2,"zone_id":"zone_a","event_type":"DWELL","dwell_s":5,"confidence":0.95},
        {"timestamp_s":9,"track_id":2,"zone_id":"zone_a","event_type":"INTERACTED_PROXY","dwell_s":5,"confidence":0.60},
    ]

    events = st.session_state.get("last_events", demo)
    metrics = aggregate_events(events)
    business = pd.read_csv("data/sample_business.csv")
    enriched = attach_business_data(metrics, business)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Tracked Visitors", int(enriched["unique_tracks"].sum()) if not enriched.empty else 0)
    c2.metric("Interaction Proxy", int(enriched["interaction"].sum()) if not enriched.empty else 0)
    c3.metric(cfg.metrics.get("primary","Intent"), f"{enriched['intent_score'].mean():.0f}/100" if not enriched.empty else "0/100")
    c4.metric("Recommendations", len(recommendations(enriched, cfg)))

    if not enriched.empty:
        st.dataframe(enriched, use_container_width=True, hide_index=True)
        fig = px.bar(
            enriched,
            x="entity_name",
            y="intent_score",
            title=cfg.metrics.get("primary","Demand Intent"),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recommended actions")
    recs = recommendations(enriched, cfg)
    if not recs:
        st.success("No priority action.")
    else:
        for rec in recs:
            st.warning(
                f"**{rec['entity']} — {rec['severity']}**\n\n"
                f"{rec['reason']}\n\n"
                f"**Action:** {rec['action']}"
            )

with tab_video:
    st.subheader("YOLO11n Baseline Analyzer")
    st.write(
        "Pilih video lokal atau URL YouTube. SightCommerce menjalankan pretrained YOLO11n hanya untuk person detection, "
        "kemudian ByteTrack dan zone logic menghasilkan physical clickstream."
    )
    if zone_mode == "Manual ROI":
        st.info("Manual ROI aktif. Kotak Product / Display zone tetap mengikuti slider di sidebar.")
    elif zone_mode == "COCO proxy object":
        st.info(f"COCO proxy aktif. Aplikasi akan membentuk zone dari deteksi kelas `{zone_proxy_class}` jika kelas itu memang muncul di video.")
    elif zone_mode == "Custom shelf model":
        st.info("Custom shelf model aktif. Aplikasi akan mendeteksi shelf dari model hasil training Anda, lalu memakainya sebagai zone analisis.")
    else:
        st.info("Auto-infer aktif. Aplikasi akan memperkirakan area shelf/display otomatis dari pola trafik pengunjung di video.")

    source_mode = st.radio(
        "Sumber video",
        ["Upload file", "YouTube URL"],
        horizontal=True,
    )
    uploaded = None
    youtube_url = ""

    if source_mode == "Upload file":
        uploaded = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv"])
    else:
        youtube_url = st.text_input(
            "URL YouTube",
            placeholder="https://www.youtube.com/watch?v=...",
        ).strip()

    max_frames = st.number_input("Max processed frames", 30, 5000, 600, 30)
    sample_every = st.number_input("Process every Nth frame", 1, 10, 2)
    render_annotated_video = st.checkbox("Render annotated watch video", value=True)
    source_ready = uploaded is not None if source_mode == "Upload file" else bool(youtube_url)
    if zone_mode == "Custom shelf model":
        source_ready = source_ready and bool(zone_custom_model)

    last_annotated_video = st.session_state.get("last_annotated_video")
    if last_annotated_video and Path(last_annotated_video).exists():
        with open(last_annotated_video, "rb") as annotated_stream:
            st.video(annotated_stream.read(), format="video/mp4")

    if st.button("Analyze with YOLO11n", type="primary", disabled=not source_ready):
        try:
            if source_mode == "Upload file":
                temp_path = persist_uploaded_video(uploaded)
            else:
                temp_path = download_youtube_video(youtube_url)

            annotated_video_path = None
            if render_annotated_video:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as annotated_file:
                    annotated_video_path = annotated_file.name

            with st.status("Running YOLO11n + ByteTrack...", expanded=True):
                from src.vision import analyze_video_with_overlay

                result = analyze_video_with_overlay(
                    temp_path,
                    cfg,
                    zone_rect_norm=zone,
                    zone_mode=(
                        "auto" if zone_mode == "Auto-infer from traffic"
                        else "custom_shelf" if zone_mode == "Custom shelf model"
                        else "coco_proxy" if zone_mode == "COCO proxy object"
                        else "manual"
                    ),
                    zone_proxy_class=zone_proxy_class,
                    zone_custom_model=zone_custom_model,
                    zone_custom_class=zone_custom_class,
                    zone_scale_x=float(zone_scale_x),
                    zone_scale_y=float(zone_scale_y),
                    max_frames=int(max_frames),
                    sample_every=int(sample_every),
                    annotated_video_path=annotated_video_path,
                )
                events = result["events"]
                st.session_state["last_events"] = events
                st.session_state["last_annotated_video"] = result["annotated_video_path"]
                st.session_state["last_zone_rect_norm"] = result["zone_rect_norm"]

            st.success(f"Extracted {len(events)} physical events.")

            inferred_zone = result.get("zone_rect_norm")
            if inferred_zone:
                zone_caption = "Active zone"
                if result.get("zone_mode") == "coco_proxy":
                    zone_caption = f"Active zone from COCO `{result.get('zone_proxy_class', zone_proxy_class)}`"
                elif result.get("zone_mode") == "custom_shelf":
                    zone_caption = f"Active zone from custom `{result.get('zone_custom_class', zone_custom_class)}`"
                st.caption(
                    f"{zone_caption}: "
                    f"x1={inferred_zone[0]:.2f}, y1={inferred_zone[1]:.2f}, "
                    f"x2={inferred_zone[2]:.2f}, y2={inferred_zone[3]:.2f}"
                )

            if result["annotated_video_path"]:
                with open(result["annotated_video_path"], "rb") as annotated_stream:
                    annotated_bytes = annotated_stream.read()
                    st.video(annotated_bytes, format="video/mp4")
                    st.download_button(
                        "Download annotated video",
                        annotated_bytes,
                        "annotated_physical_events.mp4",
                        "video/mp4",
                    )

            if events:
                df = pd.DataFrame(events)
                st.dataframe(df, use_container_width=True)
                st.download_button(
                    "Download physical_clickstream.csv",
                    df.to_csv(index=False).encode("utf-8"),
                    "physical_clickstream.csv",
                    "text/csv",
                )
            else:
                st.info("No zone events detected. Adjust the zone coordinates or use another video.")
        except Exception as exc:
            st.error(str(exc))

    st.caption(
        "Baseline INTERACTED_PROXY = person remains in the configured product/display zone "
        "for the domain dwell threshold. It is not semantic take/put/touch recognition."
    )

with tab_arch:
    st.subheader("Baseline architecture")
    st.code(
        """
YOLO11n pretrained
(person detection only)
        ↓
ByteTrack
        ↓
Track ID + trajectory
        ↓
Universal Zone Event Engine
        ↓
EXPOSED
APPROACHED
DWELL
INTERACTED_PROXY
DEEP_DWELL
        ↓
Physical Clickstream
        ↓
Domain Adapter
        ↓
Business Metrics / Recommendation
        """,
        language="text",
    )
