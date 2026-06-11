import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
import time

# =========================
# LOAD MODEL
# =========================
model = load_model("best_model.h5")
start_time=time.time()
print("\n====MODEL SUMMARY====")
model.summary(expand_nested=True)
base_model=model.get_layer("mobilenetv2_1.00_224")

print("\n ==== INTERNAL MOBILENET LAYERS ====")
for layer in base_model.layers[-30:]:
    print(layer.name)
# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# IMAGE PREDICTION
# =========================
def predict_image(img_path):

    img = cv2.imread(img_path)

    if img is None:
        print("❌ Image not found")
        return

    img_resized = cv2.resize(img, (224, 224))
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    pred = model.predict(img_resized, verbose=0)[0][0]

    fake_percent = pred * 100
    real_percent = (1 - pred) * 100
    confidence = max(fake_percent, real_percent)

    print("\n===== IMAGE RESULT =====")
    print(f"Confidence      : {confidence:.2f}%")
    print(f"Fake Percentage : {fake_percent:.2f}%")
    print(f"Real Percentage : {real_percent:.2f}%")

    if pred > 0.5:
        print("FINAL RESULT    : FAKE IMAGE")
    else:
        print("FINAL RESULT    : REAL IMAGE")


# =========================
# GRADCAM FUNCTION
# =========================
def get_gradcam_heatmap(model, img_array, last_conv_layer_name):

    base_model = model.get_layer("mobilenetv2_1.00_224")

    grad_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=[
        base_model.get_layer(last_conv_layer_name).output,
        base_model.output
    ]
)

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(img_array)

        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)

    heatmap /= np.max(heatmap) + 1e-8

    return heatmap

# =========================
# VIDEO PREDICTION
# =========================
def predict_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Error opening video")
        return

    pred_history = []

    real_count = 0
    fake_count = 0

    inconsistency_count = 0

    prev_pred = None

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        for (x, y, w, h) in faces:

            face = frame[y:y+h, x:x+w]

            if face.size == 0:
                continue

            # =========================
            # PREPROCESS
            # =========================
            face_resized = cv2.resize(face, (224, 224))

            face_input = face_resized / 255.0

            face_input = np.expand_dims(face_input, axis=0)

            # =========================
            # PREDICTION
            # =========================
            pred = model.predict(face_input, verbose=0)[0][0]
            print("prediction:",pred)
            pred_history.append(pred)

            # =========================
            # TEMPORAL CHECK
            # =========================
            if prev_pred is not None:
                if abs(pred - prev_pred) > 0.35:
                    inconsistency_count += 1

            prev_pred = pred

            # =========================
            # LABEL
            # =========================
            if pred > 0.5:
                label = f"REAL({pred*100:.2f}%)"
                color = (0, 255, 0)
                real_count += 1
            else:
                label = f"FAKE({(1-pred)*100:.2f}%)"
                color = (0, 0, 255)
                fake_count += 1

            # =========================
            # GRADCAM
            # =========================
            try:

                heatmap = get_gradcam_heatmap(
                    model,
                    face_input,
                    "out_relu"
                )

                heatmap = cv2.resize(
                    heatmap,
                    (w, h)
                )

                heatmap = np.uint8(255 * heatmap)

                heatmap = cv2.applyColorMap(
                    heatmap,
                    cv2.COLORMAP_JET
                )

                overlay = cv2.addWeighted(
                    frame[y:y+h, x:x+w],
                    0.6,
                    heatmap,
                    0.4,
                    0
                )

                frame[y:y+h, x:x+w] = overlay

            except Exception as e:
                print("GradCAM Error:", e)

            # =========================
            # DRAW
            # =========================
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                3
            )

            cv2.rectangle(
                frame,
                (x, y-35),
                (x+240, y),
                color,
                -1
            )

            cv2.putText(
                frame,
                label,
                (x+5, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        cv2.imshow("Deepfake Detection", frame)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
            cap.release()
    
            cv2.destroyAllWindows()
    # =========================
    # FINAL STATS
    # =========================
    total_frames = real_count + fake_count

    if total_frames == 0:
        print("⚠️ No faces detected")
        return

    fake_percentage = (fake_count / total_frames) * 100

    real_percentage = (real_count / total_frames) * 100

    variance = np.var(pred_history)

    print("\n===== VIDEO RESULT =====")

    print("Total Frames :", total_frames)

    print("Real Frames  :", real_count)

    print("Fake Frames  :", fake_count)

    print(f"Real %       : {real_percentage:.2f}%")

    print(f"Fake %       : {fake_percentage:.2f}%")

    print("Inconsistency:", inconsistency_count)

    print(f"Variance     : {variance:.6f}")

    # =========================
    # FINAL ANALYSIS
    # =========================

    total_frames = real_count + fake_count

    if total_frames == 0:
        print("No faces detected")
        return

    fake_percentage = (fake_count / total_frames) * 100
    real_percentage = (real_count / total_frames) * 100

    variance = np.var(pred_history)

    # =========================
    # FINAL DECISION
    # =========================

    print("\n===== FINAL VIDEO ANALYSIS =====")

    if fake_percentage >= 75:
        print("Classification : DEEPFAKE VIDEO")
        print(f"Manipulation Score : {fake_percentage:.2f}%")
        print("Risk Level : HIGH")

    elif fake_percentage >= 50:
        print("Classification : POTENTIAL DEEPFAKE")
        print(f"Manipulation Score : {fake_percentage:.2f}%")
        print("Risk Level : MEDIUM")

    else:
        print("Classification : REAL VIDEO")
        print(f"Real Confidence : {real_percentage:.2f}%")
        print("Risk Level : LOW")
    # =========================
    # STABILITY SCORE
    # =========================

    stability = (1 - variance) * 100
    stability = max(0, min(stability, 100))

    print(f"Stability Score    : {stability:.2f}%")

    # =========================
    # EXPLANATION
    # =========================

    print("\n===== EXPLANATION =====")

    if fake_percentage > 75:
        print("Majority of frames classified as manipulated.")
        print("Strong synthetic facial patterns detected.")

    elif fake_percentage > 50:
        print("Mixed real and fake characteristics detected.")
        print("Temporal inconsistencies found across frames.")

    else:
        print("Facial movements appear natural.")
        print("Frame transitions remain temporally stable.")

    if variance > 0.03:
        print("Prediction confidence changed frequently.")
        print("Temporal instability detected.")

    else:
        print("Predictions remained stable across video frames.")

    if inconsistency_count > 5:
        print("Frequent frame prediction shifts detected.")

    else:
        print("Frame-to-frame transitions appear smooth.")

    # =========================
    # GRAPH
    # =========================

    if len(pred_history) == 0:
        print("No graph data")
        return

    # Smooth graph
    window = 10
    smooth_values = []

    for i in range(len(pred_history)):

        start = max(0, i - window + 1)

        avg = np.mean(
            pred_history[start:i+1]
        )

        smooth_values.append(avg)

    frames = np.arange(len(smooth_values))

    plt.figure(figsize=(14, 6))

    # Prediction line
    plt.plot(
        frames,
        smooth_values,
        linewidth=3,
        label="Fake Probability"
    )

    # Threshold line
    threshold = 0.7

    plt.axhline(
        y=threshold,
        linestyle='--',
        linewidth=2,
        label="Fake Threshold"
    )

    # Fake region
    plt.fill_between(
        frames,
        smooth_values,
        threshold,
        where=np.array(smooth_values) >= threshold,
        alpha=0.3,
        label="Fake Region"
    )

    # Real region
    plt.fill_between(
        frames,
        smooth_values,
        threshold,
        where=np.array(smooth_values) < threshold,
        alpha=0.15,
        label="Real Region"
    )

    plt.title(
        "Temporal Deepfake Analysis",
        fontsize=18
    )

    plt.xlabel(
        "Frame Number",
        fontsize=14
    )

    plt.ylabel(
        "Fake Probability",
        fontsize=14
    )

    plt.text(
        5,
        0.95,
        f"Fake: {fake_percentage:.2f}% | Real: {real_percentage:.2f}%"
    )

    plt.ylim(0, 1)

    plt.grid(True)

    plt.legend()


    plt.savefig("temporal_analysis.png",dpi=300)

    plt.show()

# =========================
# RUN
# =========================
predict_image("test.jpg")
predict_video("download.mp4")