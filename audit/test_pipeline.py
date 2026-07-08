from pipeline.run import run_pipeline

out = run_pipeline('data/input/source_video.mp4',
                   'data/input/dubbed_audio.wav',
                   'data/tmp_regression',
                   progress=lambda p, m: print(f"[{p:3d}%] {m}"))
print(out)