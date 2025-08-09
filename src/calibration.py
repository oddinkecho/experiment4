import cv2
import numpy as np
import glob

# 设置棋盘格尺寸
chessboard_size = (9, 6)  # 9 x 6 内角点
square_size = 1.0         # 单位格子边长

# 准备世界坐标点（z=0）
objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0],
                      0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

# 存储所有图像中的角点
objpoints = []  # 3D 世界坐标
imgpoints = []  # 2D 图像坐标

# 加载所有标定图像
images = glob.glob('images/*.jpg')  

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 查找角点
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                     criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        imgpoints.append(corners2)

        # 可视化角点检测
        cv2.drawChessboardCorners(img, chessboard_size, corners2, ret)
        cv2.imshow('Corners', img)
        cv2.waitKey(200)

cv2.destroyAllWindows()

# 相机标定
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

# 打印结果
print("相机内参矩阵 (camera matrix):\n", camera_matrix)
print("畸变系数 (distortion coefficients):\n", dist_coeffs.ravel())
print("重投影误差：", ret)
