from ultralytics import YOLO, settings

model = YOLO("/home/r11525124/MASTER/Portfolio/models/yolo11_BiFPN_SPDConv.yaml")
settings.update({"wandb": True})

# Ultralytics 會自動偵測到已啟動的 wandb session 並自動將參數與 Metrics 上傳
results = model.train(
    data="/home/r11525124/MASTER/Portfolio/data/VisDrone/data.yaml",
    cfg="/home/r11525124/MASTER/Portfolio/train/cfg_III.yaml",
    imgsz=640,
    iou=0.5,
    cos_lr=True,
    device=0,
    optimizer="SGD",
    line_width=1,
    show_conf=False,
    project="Portfolio_prune",
    name="New_train"
)
