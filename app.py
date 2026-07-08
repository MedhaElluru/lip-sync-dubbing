import streamlit as st

st.set_page_config(page_title="LipSync Project", page_icon=":lips:", layout="wide")
st.title("LipSync Project")
st.caption("Telugu → English dubbing · custom CNN pipeline")
st.caption("By Medha Elluru")

tab_demo, tab_try = st.tabs(["📽️ Demo", "🎬 Try your own"])

# ============================ TAB 1: DEMO ============================
with tab_demo:
    st.subheader("Original video (Telugu)")
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        st.video("demo_assets/source_video.mp4", width=400)

    if "show" not in st.session_state:
        st.session_state.show = False

    if st.button("Run lip-sync pipeline ▶", type="primary"):
        st.session_state.show = True

    if st.session_state.show:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("New audio prediction (English)")
            st.video("demo_assets/dots_with_audio.mp4", width=400)

        with col2:
            st.subheader("Reanimated output")
            st.video("demo_assets/result_final.mp4", width=400)

        st.subheader("Strongest modulation frame")
        st.image("demo_assets/stills_compare.jpg",
                 caption="Frame with the strongest lip modulation, where the lips are most open.",
                 width=500)

# ========================= TAB 2: TRY YOUR OWN =========================
with tab_try:
    st.subheader("Try it on your own video")
    st.caption(
        "Upload a short talking-head video and a dubbed audio track. "
        "A per-video model is trained from scratch on your upload (~2-4 min)."
    )

    up_video = st.file_uploader("Video (with original audio)", type=["mp4"])
    up_audio = st.file_uploader("Dubbed audio", type=["wav"])

    def make_stills_compare(frames_dir, updated_dir, out_path):
        """Side-by-side of the frame where reanimation changed pixels the most."""
        import cv2, os
        import numpy as np
        best_i, best_d = 0, -1.0
        i = 0
        while True:
            a = cv2.imread(os.path.join(frames_dir, f"frame_{i:05d}.jpg"))
            b = cv2.imread(os.path.join(updated_dir, f"final_{i:05d}.jpg"))
            if a is None or b is None:
                break
            d = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
            if d > best_d:
                best_d, best_i = d, i
            i += 1
        a = cv2.imread(os.path.join(frames_dir, f"frame_{best_i:05d}.jpg"))
        b = cv2.imread(os.path.join(updated_dir, f"final_{best_i:05d}.jpg"))
        if a is None or b is None:
            return None
        side = np.hstack([a, b])
        cv2.putText(side, f"frame {best_i}: original | reanimated",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(out_path, side)
        return out_path

    if up_video and up_audio and st.button("Run pipeline on my files", type="primary"):
        import os, uuid
        from pipeline.run import run_pipeline

        workdir = os.path.join("data", "runs", uuid.uuid4().hex[:8])
        os.makedirs(workdir, exist_ok=True)

        video_path = os.path.join(workdir, "input_video.mp4")
        audio_path = os.path.join(workdir, "input_audio.wav")
        with open(video_path, "wb") as f:
            f.write(up_video.getbuffer())
        with open(audio_path, "wb") as f:
            f.write(up_audio.getbuffer())

        bar = st.progress(0, text="Starting...")
        try:
            out = run_pipeline(video_path, audio_path, workdir,
                               progress=lambda p, m: bar.progress(p, text=m))
            bar.progress(100, text="Done")
            st.success(f"Model trained (val_loss {out['val_loss']:.4f}) — "
                       f"{out['frames']} frames at {out['fps']:.0f} fps")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.caption("Your original video")
                st.video(video_path, width=350)
            with c2:
                st.caption("Predicted landmarks (green dots)")
                st.video(out["dots_video"], width=350)
            with c3:
                st.caption("Reanimated result")
                st.video(out["result_video"], width=350)

            st.subheader("Strongest modulation frame")
            stills = make_stills_compare(
                os.path.join(workdir, "frames"),
                os.path.join(workdir, "updated_frames"),
                os.path.join(workdir, "stills_compare.jpg"),
            )
            if stills:
                st.image(stills,
                         caption="Frame where the reanimation changed the mouth the most (original left, reanimated right).",
                         width=700)
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Pipeline failed: {e}")