from ultralytics import YOLO

# # 加载配置文件
# model = YOLO('yolov8n-cbam.yaml')
#
# # 打印模型结构，查看是否包含 CBAM 层
# print(model.model)






#def main():
#     # 1. 加载预训练模型
#     model = YOLO('yolov8n-cbam.yaml').load('yolov8n.pt')
#
#     # 2. 训练模型
#     results = model.train(
#         data='coco128.yaml',
#         epochs=300,
#         imgsz=640,
#         batch=8,
#         device='cuda',  # 如果没有GPU，改为'cpu'
#         workers=4,
#         cache = False,
#         pretrained=True,   # 显式开启预训练
#         amp=True,          # 开启混合精度，节省显存
#         name='my_model'
#     )
#
#     #3. 验证模型
#     metrics = model.val()
#     print(f"mAP50-95: {metrics.box.map:.4f}")
#     print(f"mAP50: {metrics.box.map50:.4f}")
#
#
# if __name__ == '__main__':
#     main()



'''训练模型'''
model = YOLO(r'yolov8n-cbam.yaml')

result = model.train(
    data = 'medical-pills.yaml',
    epochs = 30,
    imgsz = 640,
    workers = 0,
)
# '''相机调用'''
# model = YOLO('yolo26n.pt')
#
# results = model.predict(
#     source = 0,
#     save = False,
#     show = True,
# )



