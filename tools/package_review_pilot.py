"""Build and verify a portable copy of the blank-label 79-frame review pilot."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'reviews/pilot_79_frames_20260922'
    # Internal review tools are separate from the current three-file handoff.
    output = ROOT / 'reviews/packages'
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'Review_pilot_79_20260922.zip'
    readme = '''# 79 帧开发试标

先把 ZIP 完整解压到一个文件夹，再双击 review.html。不需要安装 Python 或运行世界模型，图像已随包提供。

1. 填自己的名字；双方各自使用同一份页面、独立标注。
2. 先看原图和相邻帧判断形状与遮挡，再切换绿色叠加检查分割。
3. 三个标签分别填写；看不清保留不确定。标签初始为空。
4. 点击导出 JSON，并实际保存文件。重新打开时可导入自己的 JSON 继续。
5. 请把导出的 JSON 交回项目负责人，保持原来的 manifest.json 与图像不变。

这些是人工操作或脚本操作世界模型得到的生成图像，不是真实机器人的拍摄图像。79 帧包括原人工操作片段的23帧及8条脚本轨迹中的56帧。

这是开发试标：场景和采样来源可见，高残差候选与时间采样混合，不能用它估计自然异常发生率，也不是严格盲测。页面隐藏分数，但不强制锁定看原图/看分割的先后顺序。

文件离线使用，不上传标注。页面内状态不能代替导出的文件。程序逻辑和图像身份已检查；实际浏览器点击流程尚未验证。
'''
    files = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    files['READ_ME_FIRST.md'] = readme.encode('utf-8')
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    files['PACKAGE_SHA256.json'] = json.dumps(checksums, indent=2).encode()
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(files)
        for name, digest in checksums.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
        manifest = json.loads(archive.read('manifest.json'))
        assert len(manifest['cases']) == 79
        for case in manifest['cases']:
            for field in ('image','previous_image','next_image','reference_image','segmentation_image'):
                assert case[field] in files, (case['case_id'],field)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'path': str(target.relative_to(ROOT)), 'bytes': target.stat().st_size, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'entries': len(files), 'cases': len(manifest['cases']), 'all_checksums_verified': True, 'all_case_images_included': True, 'labels_initially_blank': True, 'browser_interaction_verified': False}
    (output / 'review_package_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
