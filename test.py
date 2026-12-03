import os
import glob
import numpy as np
import tensorflow as tf

SAVED_MODEL_PATH = r"exported_model\saved_model"

# Cari otomatis file .tfrecord di folder proyek (prioritas folder test)
all_tfrecords = glob.glob(r"**\*.tfrecord", recursive=True)
test_files = [f for f in all_tfrecords if "test" in f.lower()]
valid_files = [f for f in all_tfrecords if "valid" in f.lower()]
tfrecord_files = test_files if test_files else (valid_files if valid_files else all_tfrecords)

CLASS_NAMES = {1: "IC", 2: "LED", 3: "Resistor"}
CLASS_THRESH = {1: 0.65, 2: 0.65, 3: 0.40}

# Pemetaan otomatis nama teks di Roboflow ke ID kelas model (1, 2, 3)
TEXT_TO_ID = {
    "ic": 1,
    "led": 2,
    "resistor": 3
}

def compute_iou(box1, box2):
    y1, x1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    y2, x2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0.0, y2 - y1) * max(0.0, x2 - x1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def compute_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])

detect_fn = tf.saved_model.load(SAVED_MODEL_PATH)
dataset = tf.data.TFRecordDataset(tfrecord_files)

gt_by_class = {1: {}, 2: {}, 3: {}}
preds_by_class = {1: [], 2: [], 3: []}
counts_eval = {c: {"TP": 0, "FP": 0, "FN": 0} for c in [1, 2, 3]}
conf_matrix = np.zeros((4, 4), dtype=int)

img_id = 0
for raw_record in dataset:
    example = tf.train.Example()
    example.ParseFromString(raw_record.numpy())
    feat = example.features.feature

    img_bytes = feat['image/encoded'].bytes_list.value[0]
    image_np = np.array(tf.image.decode_image(img_bytes, channels=3))

    ymins = feat['image/object/bbox/ymin'].float_list.value
    xmins = feat['image/object/bbox/xmin'].float_list.value
    ymaxs = feat['image/object/bbox/ymax'].float_list.value
    xmaxs = feat['image/object/bbox/xmax'].float_list.value
    class_texts = feat['image/object/class/text'].bytes_list.value

    all_gts = []
    for i in range(len(class_texts)):
        txt = class_texts[i].decode('utf-8').strip().lower()
        if txt in TEXT_TO_ID:
            c_id = TEXT_TO_ID[txt]
            all_gts.append({"cls": c_id, "box": [ymins[i], xmins[i], ymaxs[i], xmaxs[i]], "matched": False})

    for c in [1, 2, 3]:
        gt_boxes = [g["box"] for g in all_gts if g["cls"] == c]
        gt_by_class[c][img_id] = {"boxes": gt_boxes}

    detections = detect_fn(tf.convert_to_tensor(image_np)[tf.newaxis, ...])
    p_boxes = detections['detection_boxes'][0].numpy()
    p_classes = detections['detection_classes'][0].numpy().astype(int)
    p_scores = detections['detection_scores'][0].numpy()

    for i in range(len(p_scores)):
        c = p_classes[i]
        if c in [1, 2, 3] and p_scores[i] >= 0.05:
            preds_by_class[c].append((img_id, p_scores[i], p_boxes[i]))

    valid_preds = [(p_scores[i], p_classes[i], p_boxes[i]) for i in range(len(p_scores))
                   if p_classes[i] in [1, 2, 3] and p_scores[i] >= CLASS_THRESH[p_classes[i]]]
    valid_preds.sort(key=lambda x: x[0], reverse=True)

    for score, p_cls, p_box in valid_preds:
        best_iou, best_idx = 0.0, -1
        for idx_g, g in enumerate(all_gts):
            if not g["matched"]:
                iou = compute_iou(p_box, g["box"])
                if iou > best_iou:
                    best_iou, best_idx = iou, idx_g

        if best_iou >= 0.5 and best_idx != -1:
            g_cls = all_gts[best_idx]["cls"]
            all_gts[best_idx]["matched"] = True
            conf_matrix[g_cls - 1][p_cls - 1] += 1
            if g_cls == p_cls:
                counts_eval[p_cls]["TP"] += 1
            else:
                counts_eval[p_cls]["FP"] += 1
                counts_eval[g_cls]["FN"] += 1
        else:
            conf_matrix[3][p_cls - 1] += 1
            counts_eval[p_cls]["FP"] += 1

    for g in all_gts:
        if not g["matched"]:
            conf_matrix[g["cls"] - 1][3] += 1
            counts_eval[g["cls"]]["FN"] += 1

    img_id += 1

print(f"\n=== HASIL EVALUASI ({img_id} CITRA UJI) ===")
aps = []
tot_tp = tot_fp = tot_fn = 0

for c in [1, 2, 3]:
    tp, fp, fn = counts_eval[c]["TP"], counts_eval[c]["FP"], counts_eval[c]["FN"]
    tot_tp += tp; tot_fp += fp; tot_fn += fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    preds = sorted(preds_by_class[c], key=lambda x: x[1], reverse=True)
    total_gt = sum(len(gt_by_class[c][iid]["boxes"]) for iid in gt_by_class[c])
    gt_used = {iid: [False] * len(gt_by_class[c][iid]["boxes"]) for iid in gt_by_class[c]}

    tp_arr, fp_arr = np.zeros(len(preds)), np.zeros(len(preds))
    for idx, (iid, score, pbox) in enumerate(preds):
        gts = gt_by_class[c][iid]["boxes"]
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            if not gt_used[iid][j]:
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_j = iou, j
        if best_iou >= 0.5 and best_j != -1:
            tp_arr[idx] = 1
            gt_used[iid][best_j] = True
        else:
            fp_arr[idx] = 1

    cum_tp, cum_fp = np.cumsum(tp_arr), np.cumsum(fp_arr)
    ap50 = compute_ap(cum_tp / max(1, total_gt), cum_tp / np.maximum(1e-9, cum_tp + cum_fp))
    aps.append(ap50)
    print(f"{CLASS_NAMES[c]:8s} | TP:{tp:3d} FP:{fp:3d} FN:{fn:3d} | Prec:{prec*100:.2f}% | Rec:{rec*100:.2f}% | AP@0.5:{ap50*100:.2f}%")

overall_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
overall_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
f1 = (2 * overall_prec * overall_rec / (overall_prec + overall_rec)) if (overall_prec + overall_rec) > 0 else 0.0
print("-" * 72)
print(f"TOTAL    | TP:{tot_tp:3d} FP:{tot_fp:3d} FN:{tot_fn:3d} | Prec:{overall_prec*100:.2f}% | Rec:{overall_rec*100:.2f}% | F1:{f1*100:.2f}% | mAP@0.5:{np.mean(aps)*100:.2f}%")

print("\n=== CONFUSION MATRIX (Baris: Aktual | Kolom: Prediksi) ===")
print("              Pred_IC  Pred_LED  Pred_Res  Tidak_Terdeteksi")
row_names = ["Aktual_IC   ", "Aktual_LED  ", "Aktual_Res  ", "Background  "]
for r in range(4):
    print(f"{row_names[r]}   {conf_matrix[r][0]:6d}    {conf_matrix[r][1]:6d}    {conf_matrix[r][2]:6d}           {conf_matrix[r][3]:6d}")