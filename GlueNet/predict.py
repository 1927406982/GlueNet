# -*- coding:utf-8 _*-

import imutils
import pyrealsense2 as rs
import cv2
import numpy as np
from PIL import Image
from imutils import perspective
from unet import Unet
import time
import pyautogui


image_counter = 1
horizontal_length = 0.6  # 规定石材幕墙的横向胶缝长度
longitudinal_length = 0.4  # 规定石材幕墙的纵向胶缝长度

translational_color = 'yellow'  # 垂直于胶缝损伤：translational
parallel_color = 'blue'  # 平行于胶缝损伤：Parallel
color_dist = {'yellow': {'Lower': np.array([26, 43, 43]), 'Upper': np.array([34, 255, 255])},
              'blue': {'Lower': np.array([109, 168, 68]), 'Upper': np.array([129, 255, 168])}, }  #'blue': {'Lower': np.array([43, 78, 46]), 'Upper': np.array([255, 155, 255])},
'''
image_counter       用作计数器，在保存时可以实现文件名称按顺序递增
horizontal_length   用于设定不同石材幕墙的横向胶缝长度
longitudinal_length 用于设定不同石材幕墙的纵向胶缝长度
------------------------------------------------------------------------------------
在save函数中进行相关文件保存路径修改：(此处存放可供选择的保存路径)
txt_file_path          文本文件保存路径       f"D:/crack/crack_logs/target_frame.txt"                     
                       f"/home/ubuntu/Downloads/crack_linux/crack/crack_logs/target_frame.txt"  
                       
image_frame_path       原始图像帧保存路径     f"D:/crack/crack_pictures/target_frame_{counter}.png"        
                       f"/home/ubuntu/Downloads/crack_linux/crack/crack_pictures/target_frame_{counter}.png"
                       
crack_screen           窗口截图保存路径       f"D:/crack/crack_screens/screenshot_{counter}.png"          
                       f"/home/ubuntu/Downloads/crack_linux/crack/crack_screens/screenshot_{counter}.png"
------------------------------------------------------------------------------------
胶缝的破损主要为颜色变化和开裂，目前主要观测开裂损伤，包括平行和垂直于胶条两种裂缝，
分别按照开裂长度占胶条总长的百分比和裂缝的个数来判断。气泡、空鼓、缺损等可见损伤计入垂直裂缝，
但缺损类型损伤的长度大于板的10%时其将归为平行裂缝类。损伤等级为5级，即Ds-0 ~ Ds-4，具体见下表：
------------------------------------------------------------------------------------
石材幕墙密封胶损伤等级
损伤类别	         Ds-0	    Ds-1	   Ds-2	      Ds-3	     Ds-4        Ds-5
平行裂缝损伤指标    0          0 ~ 10%	   10 ~ 20%	  20 ~ 30%	 30 ~ 40%	 > 40%
应对措施	         无措施      无措施	   简单修复	  精修	     部分更换	 全部更换
垂直缝个数	     0          0 ~ 2	   3 ~ 5	  6 ~ 8	     8 ~ 10	     > 10
应对措施	         无措施      无措施	   简单修复	  精修	     部分更换	 全部更换
------------------------------------------------------------------------------------
如果多种损伤同时存在，损伤等级按照最严重的等级。颜色变化损伤定级需要根据试验室加速老化试验和电镜试验结果综合确定。
'''



''' 对于卷积神经网络识别到的损伤目标通过hsv颜色空间进行特征提取，并筛选面积大小 '''
def color_range_and_counter(img, color, area):
    hsv = cv2.inRange(img, color_dist[color]['Lower'], color_dist[color]['Upper'])
    cnts = cv2.findContours(hsv.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)  # 配合find contours函数使用 返回轮廓
    cnts = [x for x in cnts if cv2.contourArea(x) > area]  # 面积筛选
    return cnts


''' 对 realsense D435i 双目相机所得到的目标框的深度信息进行计算，得到所框选目标的长度和高度'''
def real_sense_get(depth_frame, depth_intr, tl, tr, br, bl):
    dis1 = depth_frame.get_distance(int(tl[0]), int(tl[1]))
    dis2 = depth_frame.get_distance(int(tr[0]), int(tr[1]))
    dis3 = depth_frame.get_distance(int(bl[0]), int(bl[1]))

    camera_coordinate1 = rs.rs2_deproject_pixel_to_point(intrin=depth_intr, pixel=[tl[0], tl[1]], depth=dis1)
    camera_coordinate2 = rs.rs2_deproject_pixel_to_point(intrin=depth_intr, pixel=[tr[0], tr[1]], depth=dis2)
    camera_coordinate3 = rs.rs2_deproject_pixel_to_point(intrin=depth_intr, pixel=[bl[0], bl[1]], depth=dis3)

    length1 = np.sqrt(((camera_coordinate2[0] - camera_coordinate1[0]) ** 2) +  # length1——>len：矩形的长
                      ((camera_coordinate2[1] - camera_coordinate1[1]) ** 2) +
                      ((camera_coordinate2[2] - camera_coordinate1[2]) ** 2))
    length2 = np.sqrt(((camera_coordinate3[0] - camera_coordinate1[0]) ** 2) +  # length2——>wid：矩形的宽
                      ((camera_coordinate3[1] - camera_coordinate1[1]) ** 2) +
                      ((camera_coordinate3[2] - camera_coordinate1[2]) ** 2))
    return length1, length2


'''对目标进行框选，计算损伤个数，计算损伤比例，并返回相关值'''
def object_length_measure( color, depth_frame, depth_intr):

    len_list = []
    wid_list = []
    gs_frame = cv2.GaussianBlur(color, (5, 5), 0)   # 高斯模糊
    hsv = cv2.cvtColor(gs_frame, cv2.COLOR_BGR2HSV)              # 转化成HSV图像
    erode_hsv = cv2.erode(hsv, None, iterations=2)        # 腐蚀 粗的变细
    cnts_trans = color_range_and_counter(erode_hsv, translational_color, 50)
    cnts_paras = color_range_and_counter(erode_hsv, parallel_color, 50)

    num_elements = len(cnts_trans)

    '''cnts_line 垂直于胶缝的裂缝目标，num_elements中已经存放垂直于胶缝损伤目标的数量，以下操作为将该目标进行矩形框选便于查看'''
    for cnt_line in cnts_trans:
        box = cv2.minAreaRect(cnt_line)
        box = cv2.boxPoints(box)
        box = np.array(box, dtype="int")
        box = perspective.order_points(box)
        (tl, tr, br, bl) = box

        # 添加坐标有效性检查
        x1, y1 = int(tl[0]), int(tl[1])
        x2, y2 = int(tr[0]), int(tr[1])
        x3, y3 = int(bl[0]), int(bl[1])

        if 0 <= x1 < depth_frame.width and 0 <= y1 < depth_frame.height and \
                0 <= x2 < depth_frame.width and 0 <= y2 < depth_frame.height and \
                0 <= x3 < depth_frame.width and 0 <= y3 < depth_frame.height:

            cv2.drawContours(color, [np.intp(box)], -1, (100, 255, 255), 1)

        else:
            print("警告：石材边框线水平像素坐标超出深度图像的范围")
            break

    # cnts_para 平行于胶缝损伤 框选 长度计算
    for cnt_para in cnts_paras:
        box = cv2.minAreaRect(cnt_para)
        box = cv2.boxPoints(box)
        box = np.array(box, dtype="int")
        box = perspective.order_points(box)
        (tl, tr, br, bl) = box

        list__ = []  # 所有平行于胶缝的横坐标

        # 添加坐标有效性检查
        x1, y1 = int(tl[0]), int(tl[1])
        x2, y2 = int(tr[0]), int(tr[1])
        x3, y3 = int(bl[0]), int(bl[1])

        if 0 <= x1 < depth_frame.width and 0 <= y1 < depth_frame.height and \
                0 <= x2 < depth_frame.width and 0 <= y2 < depth_frame.height and \
                0 <= x3 < depth_frame.width and 0 <= y3 < depth_frame.height:

            list__.append(float((tl[0] + tr[0]) / 2))  # 列表代表点横纵坐标
            cv2.drawContours(color, [np.intp(box)], -1, (255, 255, 0), 1)  #

            Ll = real_sense_get(depth_frame, depth_intr, tl, tr, br, bl)
            length1 = Ll[0]
            length2 = Ll[1]

            len_list.append(length1)
            wid_list.append(length2)

            mid_pt_horizontal = (tl[0] + int(abs(tr[0] - tl[0]) / 2), tl[1] + int(abs(tr[1] - tl[1]) / 2))
            mid_pt_verticle = (tr[0] + int(abs(tr[0] - br[0]) / 2), tr[1] + int(abs(tr[1] - br[1]) / 2))

            cv2.putText(color, "len:" + "{:.1f}".format(length1 * 1000),
                        (int(mid_pt_horizontal[0] - 25), int(mid_pt_horizontal[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            cv2.putText(color, "wid:" + "{:.1f}".format(length2 * 1000),
                        (int(mid_pt_verticle[0] + 10), int(mid_pt_verticle[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        else:
            print("警告：石材边框线竖直像素坐标超出深度图像的范围")
            break
    lens = sum(len_list)  # lens表示所有目标的len的总长度
    wids = sum(wid_list)  # wids表示所有目标的wid的总长度

    len_list.clear()
    wid_list.clear()


    return num_elements, lens, wids


'''计算某一目标的损伤等级'''
def count_percentage(num, length, all_length, ds=0):
    # 计算某一值时，将其他值赋0，如对num计数时将length设为0
    ratio = length / all_length
    # 平行胶缝损伤目标占据横向胶缝的比例
    # 垂直胶缝损伤目标占据纵向胶缝的比例

    if 0 < ratio <= 0.1 or 0 < num <= 2:
        ds = 0
        # print(f"当前胶缝损伤等级为Ds-{ds}，无维修建议")
    elif 0.1 < ratio <= 0.2 or 2 < num <= 5:
        ds = 1
        # print(f"当前胶缝损伤等级为Ds-{ds}，需要简单修复")
    elif 0.2 < ratio <= 0.3 or 5 < num <= 8:
        ds = 2
        # print(f"当前胶缝损伤等级为Ds-{ds}，需要精修")
    elif 0.3 < ratio <= 0.4 or 8 < num <= 10:
        ds = 3
        # print(f"当前胶缝损伤等级为Ds-{ds}，需要部分更换")
    elif 0.4 < ratio <= 1 or num > 10:
        ds = 4
        # print(f"当前胶缝损伤等级为Ds-{ds}，需要全部更换")
    elif ratio > 1:
        ds = 4
        ratio = 1
        # print(f"当前胶缝损伤等级为Ds-{ds}，需要全部更换")
    return ds, ratio


'''对相关文件保存txt，image，screenshot，此处修改保存路径'''
def save(num, len, wid, length, width, counter):
    global image_counter
    ds = [0, 0, 0]  # ds 用于存放不同的损伤等级，ds[0]是横向平行胶缝损伤等级，ds[1]是纵向平行胶缝损伤等级，ds[2]是垂直胶缝损伤等级
    ratio = [0, 0, 0]  # 存放平行胶缝损伤所占据比例值，便于输出
    ds[0], ratio[0] = count_percentage(0, len, length, ds[0])  # 计算横向损伤所占比例
    ds[1], ratio[1] = count_percentage(0, wid, width, ds[1])  # 计算纵向损伤所占比例
    ds[2], ratio[2] = count_percentage(num, 0, 1, ds[2])  # 计算垂直胶缝损伤个数
    Ds = max(ds)
    # print (f"当前胶缝损伤的等级为Ds-{Ds}")
    if Ds == 0:
        return
    else :

        # 保存文本文档
        txt_file_path = f"D:/crack/crack_logs/target_frame.txt"
        with open(txt_file_path, "a") as file_txt:
            file_txt.write(f"frame_number {counter}：")
            file_txt.write( "当前胶缝损伤等级为Ds-{:d}，横向平行胶缝损伤占比为{:.1f}% ，纵向平行胶缝损伤占比为{:.1f}%，垂直于胶缝损伤的个数为{:d}。". \
                        format(Ds, ratio[0] * 100, ratio[1] * 100, num))
            print( "当前胶缝损伤等级为Ds-{:d}，横向平行胶缝损伤占比为{:.1f}% ，纵向平行胶缝损伤占比为{:.1f}%，垂直于胶缝损伤的个数为{:d}。". \
                        format(Ds, ratio[0] * 100, ratio[1] * 100, num))
            file_txt.write("\n")
            print(f"Image data has been saved to target_frame.txt .")

        # 保存图像帧 实际使用时将下面第二行注释去掉，同时修改路径
        image_frame_path = f"D:/crack/crack_pictures/target_frame_{counter}.png"
        cv2.imwrite(image_frame_path, color_image)
        print(f"保存第 {counter} 张满足条件的图像帧")

        # 保存窗口截图
        crack_screen = f"D:/crack/crack_screens/screenshot_{counter}.png"
        capture_screen(counter, crack_screen)
        image_counter += 1


'''对窗口截图并保存操作函数封装'''
def capture_screen(counter, path):
    x, y, width, height = cv2.getWindowImageRect('RealSense')
    screenshot = pyautogui.screenshot(region=(x, y, width, height))  # 使用 pyautogui 截屏
    screenshot.save(path)  # 将截屏保存为图像文件
    # print("图像数据已保存")


if __name__ == "__main__":

    unet = Unet()
    video_fps = 25.0
    # Configure depth and color streams
    pipeline = rs.pipeline()
    # 创建 config 对象：
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    # Start streaming
    pipeline.start(config)
    # 图像对齐
    align_to = rs.stream.color
    align = rs.align(align_to)
    fps = 0.0
    target_start_time = 0
    try:
        while (True):
            t1 = time.time()
            # Wait for a coherent pair of frames（一对连贯的帧）: depth and color
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            aligned_depth_frame = aligned_frames.get_depth_frame()
            # 深度参数，像素坐标系转相机坐标系用到
            depth_intrin = aligned_depth_frame.profile.as_video_stream_profile().intrinsics
            color_frame = aligned_frames.get_color_frame()
            # depth_frame = frames.get_depth_frame()
            # color_frame = frames.get_color_frame()
            if not aligned_depth_frame or not color_frame:
                continue
            # 深度图
            depth_image = np.asanyarray(aligned_depth_frame.get_data())
            # 彩色图
            color_image = np.asanyarray(color_frame.get_data())
            # 格式转变，BGRtoRGB
            frame = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            # 转变成Image
            frame = Image.fromarray(np.uint8(frame))

            # 进行检测
            frame = np.array(unet.detect_image(frame))
            # RGBtoBGR满足opencv显示格式
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


            n, l, w = object_length_measure(frame, aligned_depth_frame, depth_intr=depth_intrin)
            print('----------------------------开始----------------------------')
            fps = (fps + (1. / (time.time() - t1))) / 2
            print("fps= %.2f" % (fps))
            frame = cv2.putText(frame, "fps= %.2f" % (fps), (0, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            # Show images
            cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)  #
            cv2.imshow('RealSense', frame)
            save(n, l, w, horizontal_length, longitudinal_length, image_counter)

            c = cv2.waitKey(1) & 0xff
            # 如果按下ESC则关闭窗口（ESC的ascii码为27），同时跳出循环
            if c == 27:
                cv2.destroyAllWindows()
                break
    finally:
        # Stop streaming
        pipeline.stop()
