from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import gradio as gr
from gradio.i18n import I18nData


ChoiceValue: TypeAlias = str | int | float
Choice: TypeAlias = ChoiceValue | tuple[str | I18nData, ChoiceValue]


_ZH_CN = {
    "YOLO26 Vision Hub": "YOLO26 视觉中心",
    "# YOLO26 Vision Hub": "# YOLO26 视觉中心",
    "Dashboard": "总览",
    "Datasets": "数据集",
    "Training": "训练",
    "Configuration": "配置",
    "Monitor": "监控",
    "Export": "导出",
    "Inference": "推理",
    "Experiments": "实验",
    "## System Status": "## 系统状态",
    "Devices": "设备",
    "Active training jobs": "活跃训练任务数",
    "## Recent Activity": "## 最近活动",
    "## Quick Start": "## 快速开始",
    "Use the tabs above to switch to Training or Inference.": "使用上方标签页切换到训练或推理。",
    "Go to the **Training** tab → **Configuration** to start a job.": "前往 **训练** → **配置** 标签页开始任务。",
    "Go to the **Inference** tab to run image/video/batch inference.": "前往 **推理** 标签页运行图像、视频或批量推理。",
    "## Dataset Upload & Format Detection": "## 数据集上传与格式识别",
    "Dataset archive": "数据集压缩包",
    "Local dataset path (optional)": "本地数据集路径（可选）",
    "Extraction root": "解压根目录",
    "Detect format": "识别格式",
    "Dataset directory": "数据集目录",
    "Detected format": "识别结果",
    "Result": "结果",
    "Preview": "预览",
    "Page": "页码",
    "Page size": "每页数量",
    "Load preview": "加载预览",
    "Error": "错误",
    "Info": "信息",
    "Images": "图像",
    "Dataset directory not set": "未设置数据集目录",
    "Stats": "统计",
    "Compute stats": "计算统计",
    "Class distribution": "类别分布",
    "Supported: COCO → YOLO, YOLO → COCO, VOC → YOLO (outputs a new dataset directory)": "支持：COCO → YOLO、YOLO → COCO、VOC → YOLO（会输出一个新的数据集目录）",
    "Output root": "输出根目录",
    "Target format": "目标格式",
    "Convert": "转换",
    "Conversion result": "转换结果",
    "Versions": "版本",
    "Refresh versions": "刷新版本",
    "Version history": "版本历史",
    "Model": "模型",
    "Task": "任务",
    "Dataset path": "数据集路径",
    "Path to dataset yaml/folder": "数据集 yaml/目录路径",
    "Device": "设备",
    "## Hyperparameters": "## 超参数",
    "## SwanLab": "## SwanLab",
    "## Monitor": "## 监控",
    "Mode": "模式",
    "API key": "API Key",
    "Project": "项目",
    "Experiment name": "实验名称",
    "Submit result": "提交结果",
    "Start Training": "开始训练",
    "SwanLab API key required for cloud mode": "云端模式需要 SwanLab API Key",
    "detect": "检测",
    "segment": "分割",
    "classify": "分类",
    "pose": "姿态",
    "obb": "旋转框",
    "ocr": "文字识别",
    "disabled": "禁用",
    "local": "本地",
    "cloud": "云端",
    "Epochs": "训练轮数",
    "Number of training epochs.": "训练轮数。",
    "Batch Size": "批大小",
    "Batch size per iteration.": "每次迭代的批大小。",
    "Image Size": "图像尺寸",
    "Input image size (pixels).": "输入图像尺寸（像素）。",
    "Initial Learning Rate": "初始学习率",
    "Initial learning rate.": "初始学习率。",
    "Optimizer": "优化器",
    "Optimizer type.": "优化器类型。",
    "Augment": "数据增强",
    "Enable data augmentation.": "启用数据增强。",
    "HSV-H": "HSV-H",
    "HSV hue augmentation fraction.": "HSV 色相增强比例。",
    "HSV-S": "HSV-S",
    "HSV saturation augmentation fraction.": "HSV 饱和度增强比例。",
    "HSV-V": "HSV-V",
    "HSV value augmentation fraction.": "HSV 明度增强比例。",
    "Degrees": "旋转角度",
    "Rotation degrees (+/-).": "旋转角度（+/-）。",
    "Translate": "平移",
    "Translation fraction.": "平移比例。",
    "Scale": "缩放",
    "Scale gain.": "缩放增益。",
    "Flip LR": "左右翻转",
    "Left-right flip probability.": "左右翻转概率。",
    "Mosaic": "马赛克",
    "Mosaic augmentation probability.": "马赛克增强概率。",
    "Config Path": "配置路径",
    "Path to a PaddleOCR training config (yaml).": "PaddleOCR 训练配置（yaml）路径。",
    "Path to an MMSegmentation config .py file (hint: configs/... ).": "MMSegmentation 配置 .py 文件路径（例如：configs/...）。",
    "Path to an MMDetection config .py file (hint: configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py).": "MMDetection 配置 .py 文件路径（例如：configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py）。",
    "Work Dir": "工作目录",
    "Output directory for logs/checkpoints.": "日志和检查点的输出目录。",
    "Max training epochs (overrides config if supported).": "最大训练轮数（若支持则覆盖配置）。",
    "Batch size (overrides config if supported).": "批大小（若支持则覆盖配置）。",
    "Language": "语言",
    "OCR language for inference presets (e.g. en, ch, ch_sim).": "OCR 预设语言（例如 en、ch、ch_sim）。",
    "Provide a Job ID (recommended) or a Task ID to start monitoring.": "填写 Job ID（推荐）或 Task ID 开始监控。",
    "Job ID": "任务编号",
    "Task ID": "任务 ID",
    "Celery task id (optional if Job ID is set)": "Celery 任务 ID（若已填写 Job ID 可不填）",
    "Start Monitor": "开始监控",
    "Cancel Training": "取消训练",
    "Status": "状态",
    "Progress (%)": "进度（%）",
    "Loss / Metrics": "损失 / 指标",
    "Logs": "日志",
    "Cancel result": "取消结果",
    "Experiment": "实验",
    "Refresh experiments": "刷新实验",
    "Format": "格式",
    "Refresh formats": "刷新格式",
    "## Export Parameters": "## 导出参数",
    "Export job id": "导出任务编号",
    "Export status": "导出状态",
    "Refresh status": "刷新状态",
    "## History": "## 历史记录",
    "job_id": "任务编号",
    "format": "格式",
    "status": "状态",
    "file_size": "文件大小",
    "created_at": "创建时间",
    "## Download": "## 下载",
    "Get download file": "获取下载文件",
    "Export file": "导出文件",
    "Image": "图像",
    "Run Inference": "运行推理",
    "Annotated": "标注结果",
    "Prediction": "预测结果",
    "idx": "序号",
    "cls": "类别",
    "conf": "置信度",
    "x1": "x1",
    "y1": "y1",
    "x2": "x2",
    "y2": "y2",
    "No image provided": "未提供图像",
    "Video": "视频",
    "Run Video Inference": "运行视频推理",
    "Annotated video": "标注视频",
    "No video provided": "未提供视频",
    "Batch": "批量",
    "Input folder": "输入目录",
    "Path to image folder": "图像目录路径",
    "Output folder": "输出目录",
    "Run Batch Inference": "运行批量推理",
    "Progress": "进度",
    "Results": "结果",
    "starting": "启动中",
    "completed": "已完成",
    "running": "运行中",
    "queued": "排队中",
    "failed": "失败",
    "cancelled": "已取消",
    "cancelling": "取消中",
    "connected": "已连接",
    "idle_timeout": "空闲超时",
    "Input directory not found": "未找到输入目录",
    "No images found": "未找到图像",
    "Processed": "已处理",
    "Browse": "浏览",
    "Project id (optional)": "项目编号（可选）",
    "Model (optional)": "模型（可选）",
    "Metric sort key (optional)": "指标排序键（可选）",
    "e.g. metrics/mAP50-95(B)": "例如：metrics/mAP50-95(B)",
    "Sort order": "排序方式",
    "Refresh": "刷新",
    "experiment_id": "实验编号",
    "project_id": "项目编号",
    "task": "任务",
    "updated_at": "更新时间",
    "metrics_json": "指标 JSON",
    "Compare": "对比",
    "Enter 2+ experiment IDs to compare core metrics, overlay curves, and diff configs.": "输入 2 个及以上实验编号，对比核心指标、叠加曲线和配置差异。",
    "Experiment IDs (comma separated)": "实验编号（逗号分隔）",
    "e.g. 12, 15, 19": "例如：12, 15, 19",
    "Core metrics": "核心指标",
    "Overlay curves (loss + mAP)": "叠加曲线（loss + mAP）",
    "Config diffs": "配置差异",
    "Audit Logs": "审计日志",
    "User id (optional)": "用户编号（可选）",
    "Action prefix (optional)": "动作前缀（可选）",
    "e.g. training.": "例如：training.",
    "Audit logs": "审计日志",
    "desc": "降序",
    "asc": "升序",
}


UI_I18N = gr.I18n(**{"zh-CN": _ZH_CN, "zh": _ZH_CN, "zh-Hans": _ZH_CN})


def t(text: str) -> I18nData:
    return UI_I18N(text)


def ts(text: str) -> str:
    return str(t(text))


def zh(text: str) -> str:
    return _ZH_CN.get(text, text)


def localize_text(text: str | None) -> str | gr.I18nData | None:
    if not text:
        return text
    return t(text)


def localize_choices(values: Sequence[ChoiceValue]) -> list[Choice]:
    localized: list[Choice] = []
    for value in values:
        if isinstance(value, str) and value:
            localized.append((zh(value), value))
        else:
            localized.append(value)
    return localized


def normalize_localized_value(value: ChoiceValue | None, allowed: Sequence[ChoiceValue]) -> ChoiceValue | None:
    """
    Best-effort normalization for UI values that may arrive localized (e.g. "检测")
    while backend expects the canonical key (e.g. "detect").

    - If `value` is already in `allowed`, it is returned unchanged.
    - If `value` is a localized label produced by `zh(v)` for some allowed string `v`,
      it is mapped back to `v`.
    """
    if value is None:
        return None
    if value in allowed:
        return value

    if isinstance(value, str):
        for candidate in allowed:
            if isinstance(candidate, str) and candidate and zh(candidate) == value:
                return candidate
    return value


def localize_choice_pairs(values: Sequence[tuple[str, ChoiceValue]]) -> list[tuple[str, ChoiceValue]]:
    return [(zh(label), value) for label, value in values]


def localize_headers(headers: Sequence[str]) -> list[str]:
    return [zh(header) for header in headers]
