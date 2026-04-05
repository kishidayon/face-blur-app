import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(layout="wide")
st.title("📸 顔ぼかし・モザイクアプリ（完成UI版）")

uploaded_file = st.file_uploader("画像をアップロード", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    h, w, _ = img.shape

    # 顔検出（固定）
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if "faces" not in st.session_state:
        st.session_state.faces = faces

    if "points" not in st.session_state:
        st.session_state.points = []

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("① 顔検出")

        face_flags = []

        for i in range(len(st.session_state.faces)):
            flag = st.checkbox(f"No.{i+1} を適用（顔）", value=True)
            face_flags.append(flag)

        st.subheader("② 手動追加")

        coords = streamlit_image_coordinates(image)

        if st.button("この位置を追加"):
            if coords:
                st.session_state.points.append(coords)

        if st.button("手動リセット"):
            st.session_state.points = []

        manual_flags = []
        manual_sizes = []

        base_index = len(st.session_state.faces)

        for i in range(len(st.session_state.points)):
            display_number = base_index + i + 1

            st.write(f"手動 No.{display_number}")
            flag = st.checkbox(f"No.{display_number} を適用", value=True)
            size = st.slider(f"No.{display_number} サイズ", 20, 300, 100)

            manual_flags.append(flag)
            manual_sizes.append(size)

        st.subheader("③ 加工設定")

        shape = st.radio("形状", ["四角", "円"])
        mode = st.radio("加工方法", ["モザイク", "ぼかし"])
        level = st.slider("強さ", 5, 50, 15)

    with col2:
        st.subheader("④ プレビュー")

        result_img = img.copy()

        def apply_effect(region, w, h):
            if mode == "モザイク":
                small = cv2.resize(region, (level, level))
                return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                k = level if level % 2 == 1 else level + 1
                return cv2.GaussianBlur(region, (k, k), 0)

        # 顔処理
        for i, ((x, y, fw, fh), flag) in enumerate(zip(st.session_state.faces, face_flags)):
            if flag:
                region = result_img[y:y+fh, x:x+fw]
                result_img[y:y+fh, x:x+fw] = apply_effect(region, fw, fh)

        # 手動処理
        for i, (pt, flag, size) in enumerate(zip(st.session_state.points, manual_flags, manual_sizes)):
            cx, cy = int(pt["x"]), int(pt["y"])

            if shape == "四角":
                x1 = max(cx - size//2, 0)
                y1 = max(cy - size//2, 0)
                x2 = min(cx + size//2, w)
                y2 = min(cy + size//2, h)

                if flag:
                    region = result_img[y1:y2, x1:x2]
                    result_img[y1:y2, x1:x2] = apply_effect(region, x2-x1, y2-y1)

            else:
                if flag:
                    mask = np.zeros_like(result_img)
                    cv2.circle(mask, (cx, cy), size//2, (255,255,255), -1)
                    blurred = apply_effect(result_img, w, h)
                    result_img = np.where(mask==255, blurred, result_img)

        # 表示用
        display_img = result_img.copy()

        index = 1

        # 顔枠＆番号
        for (x, y, fw, fh) in st.session_state.faces:
            cv2.rectangle(display_img, (x, y), (x+fw, y+fh), (0,255,0), 2)
            cv2.putText(display_img, str(index), (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
            index += 1

        # 手動枠＆番号
        for i, pt in enumerate(st.session_state.points):
            cx, cy = int(pt["x"]), int(pt["y"])
            size = manual_sizes[i] if i < len(manual_sizes) else 100

            if shape == "四角":
                x1 = max(cx - size//2, 0)
                y1 = max(cy - size//2, 0)
                x2 = min(cx + size//2, w)
                y2 = min(cy + size//2, h)

                cv2.rectangle(display_img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(display_img, str(index), (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
            else:
                cv2.circle(display_img, (cx, cy), size//2, (0,255,0), 2)
                cv2.putText(display_img, str(index), (cx, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

            index += 1

        st.image(display_img, channels="RGB", use_container_width=True)

        # ダウンロード（枠なし）
        result_pil = Image.fromarray(result_img)
        buf = io.BytesIO()
        result_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            "ダウンロード（枠なし）",
            data=byte_im,
            file_name="processed.png",
            mime="image/png"
        )