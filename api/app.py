from fastapi import FastAPI
from contextlib import asynccontextmanager
from api.detector import Detector
from api import ROOT

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 資源池初始化
    app.state.models = {
        "yolo": Detector(ROOT / "weights" / "Proposed" / "best.pt")
    }
    yield
    # 清理
    app.state.models.clear()

app = FastAPI(title="UAV-YOLO Detection System", lifespan=lifespan)