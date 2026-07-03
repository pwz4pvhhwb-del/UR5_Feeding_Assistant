# 使用前请根据实际情况修改以下路径
DATA_PATH = "./data/"  # 原路径: /home/xiao/feeding_dataset/

for p in P04 P05 P06 P07 P08 P09 P10 P11 P12; do
  echo "Auto labeling $p ..."

  yolo detect predict \
  model=/home/xiao/feeding_dataset/runs/mouth_yolov8n_pilot/weights/best.pt \
  source=/home/xiao/feeding_dataset/frames_selected/$p \
  imgsz=640 \
  conf=0.15 \
  max_det=1 \
  save_txt=True \
  project=/home/xiao/feeding_dataset/auto_labels \
  name=${p}_pred \
  exist_ok=True

  if [ -d ~/feeding_dataset/auto_labels/${p}_pred/labels ]; then
    cp ~/feeding_dataset/auto_labels/${p}_pred/labels/*.txt \
    ~/feeding_dataset/frames_selected/$p/
  fi

  cp ~/feeding_dataset/classes.txt \
  ~/feeding_dataset/frames_selected/$p/classes.txt

  for img in ~/feeding_dataset/frames_selected/$p/*.jpg; do
    txt="${img%.jpg}.txt"
    [ -f "$txt" ] || touch "$txt"
  done
done
