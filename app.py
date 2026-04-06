import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(layout="wide")
st.title("📸 ぼかし・モザイク・圧縮アプリ（完成版）")

uploaded_file = st.file_uploader("画像をアップロード", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    h, w, _ = img.shape

    # 初期化
    if "faces" not in st.session_state:
        st.session_state.faces = []
    if "points" not in st.session_state:
        st.session_state.points = []
    if "last_click" not in st.session_state:
        st.session_state.last_click = None
    if "compress_mode" not in st.session_state:
        st.session_state.compress_mode = False

    # ======================
    # 加工設定
    # ======================
    st.subheader("① 加工設定")
    shape = st.radio("形状", ["四角", "楕円"])
    mode = st.radio("加工方法", ["モザイク", "ぼかし"])
    level = st.slider("強さ", 5, 50, 15)

    # ======================
    # 顔検出
    # ======================
    if st.button("🔍 顔検出"):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        detected = cascade.detectMultiScale(gray, 1.3, 5)

        st.session_state.faces = [
            {"id": i + 1, "box": face}
            for i, face in enumerate(detected)
        ]

    # ======================
    # 顔設定
    # ======================
    st.subheader("② 顔設定")
    face_flags = {}
    for face in st.session_state.faces:
        fid = face["id"]
        face_flags[fid] = st.checkbox(f"No.{fid} を適用", value=True)

    # ======================
    # 手動追加
    # ======================
    st.subheader("③ 手動追加")

    zoom = st.slider("画像サイズ（％）", 30, 120, 70)
    display_w = int(w * zoom / 100)
    display_h = int(h * zoom / 100)

    resized = image.resize((display_w, display_h))
    display_img = np.array(resized).copy()

    coords = streamlit_image_coordinates(display_img)

    if coords:
        if st.session_state.last_click != coords:
            ox = int(coords["x"] * w / display_w)
            oy = int(coords["y"] * h / display_h)
            st.session_state.points.append({"x": ox, "y": oy})
            st.session_state.last_click = coords

    col1, col2 = st.columns(2)
    with col1:
        if st.button("↩ 戻る"):
            if st.session_state.points:
                st.session_state.points.pop()
    with col2:
        if st.button("リセット"):
            st.session_state.points = []

    manual_flags = []
    manual_w = []
    manual_h = []

    base_index = len(st.session_state.faces)

    for i, pt in enumerate(st.session_state.points):
        num = base_index + i + 1
        st.write(f"手動 No.{num}")

        flag = st.checkbox(f"No.{num} を適用", value=True)
        width = st.slider(f"No.{num} 横", 20, 300, 100)
        height = st.slider(f"No.{num} 縦", 20, 300, 100)

        manual_flags.append(flag)
        manual_w.append(width)
        manual_h.append(height)

    # ======================
    # 加工処理
    # ======================
    result = img.copy()

    def apply_effect(region, w, h):
        if mode == "モザイク":
            small = cv2.resize(region, (level, level))
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            k = level if level % 2 == 1 else level + 1
            return cv2.GaussianBlur(region, (k, k), 0)

    # 顔処理（楕円対応）
    for face in st.session_state.faces:
        fid = face["id"]
        x, y, fw, fh = face["box"]

        if face_flags.get(fid, False):
            if shape == "四角":
                region = result[y:y+fh, x:x+fw]
                result[y:y+fh, x:x+fw] = apply_effect(region, fw, fh)
            else:
                mask = np.zeros_like(result)
                cx = x + fw // 2
                cy = y + fh // 2

                cv2.ellipse(mask, (cx, cy),
                            (fw//2, fh//2),
                            0, 0, 360,
                            (255,255,255), -1)

                blurred = apply_effect(result, w, h)
                result = np.where(mask==255, blurred, result)

    # 手動処理
    for i, pt in enumerate(st.session_state.points):
        if not manual_flags[i]:
            continue

        cx, cy = pt["x"], pt["y"]
        w_size = manual_w[i]
        h_size = manual_h[i]

        if shape == "四角":
            x1 = max(cx - w_size//2, 0)
            y1 = max(cy - h_size//2, 0)
            x2 = min(cx + w_size//2, w)
            y2 = min(cy + h_size//2, h)

            region = result[y1:y2, x1:x2]
            result[y1:y2, x1:x2] = apply_effect(region, x2-x1, y2-y1)

        else:
            mask = np.zeros_like(result)
            cv2.ellipse(mask, (cx, cy),
                        (w_size//2, h_size//2),
                        0, 0, 360,
                        (255,255,255), -1)

            blurred = apply_effect(result, w, h)
            result = np.where(mask==255, blurred, result)

    # ======================
    # 表示（枠あり）
    # ======================
    final_display = cv2.resize(result, (display_w, display_h))

    for face in st.session_state.faces:
        fid = face["id"]
        x, y, fw, fh = face["box"]

        zx1 = int(x * display_w / w)
        zy1 = int(y * display_h / h)
        zx2 = int((x+fw) * display_w / w)
        zy2 = int((y+fh) * display_h / h)

        cv2.rectangle(final_display, (zx1, zy1), (zx2, zy2), (0,255,0), 2)
        cv2.putText(final_display, str(fid), (zx1, zy1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    for i, pt in enumerate(st.session_state.points):
        num = base_index + i + 1

        zx = int(pt["x"] * display_w / w)
        zy = int(pt["y"] * display_h / h)

        ws = int(manual_w[i] * display_w / w)
        hs = int(manual_h[i] * display_h / h)

        if shape == "四角":
            cv2.rectangle(final_display,
                          (zx - ws//2, zy - hs//2),
                          (zx + ws//2, zy + hs//2),
                          (255,0,0), 2)
        else:
            cv2.ellipse(final_display, (zx, zy),
                        (ws//2, hs//2),
                        0, 0, 360,
                        (255,0,0), 2)

        cv2.putText(final_display, str(num), (zx, zy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    st.image(final_display, channels="RGB", use_container_width=True)

    # ======================
    # ダウンロード＋圧縮
    # ======================
    st.markdown("---")
    col_dl, col_comp = st.columns(2)

    buf = io.BytesIO()
    Image.fromarray(result).save(buf, format="PNG")

    with col_dl:
        st.download_button(
            "ダウンロード",
            data=buf.getvalue(),
            file_name="result.png",
            mime="image/png"
        )

    with col_comp:
        if st.button("圧縮する"):
            st.session_state.compress_mode = True

    if st.session_state.compress_mode:
        st.subheader("④ 画像圧縮")

        level_label = st.radio("圧縮レベル", ["高（軽い）", "中", "低（高画質）"])
        quality = 30 if level_label == "高（軽い）" else 60 if level_label == "中" else 90

        before_buf = io.BytesIO()
        Image.fromarray(result).save(before_buf, format="PNG")
        before_size = len(before_buf.getvalue()) / 1024

        after_buf = io.BytesIO()
        Image.fromarray(result).save(after_buf, format="JPEG", quality=quality)
        after_size = len(after_buf.getvalue()) / 1024

        reduction = (before_size - after_size) / before_size * 100 if before_size > 0 else 0
        saved = before_size - after_size

        col1, col2 = st.columns(2)

        with col1:
            st.write("Before（元画像）")
            st.image(result, channels="RGB")
            st.write(f"{before_size:.1f} KB")

        with col2:
            st.write("After（圧縮後）")
            st.image(Image.open(after_buf))
            st.write(f"{after_size:.1f} KB（-{reduction:.1f}% / -{saved:.1f} KB）")

        st.download_button(
            "圧縮済みダウンロード",
            data=after_buf.getvalue(),
            file_name="compressed.jpg",
            mime="image/jpeg"
        )
