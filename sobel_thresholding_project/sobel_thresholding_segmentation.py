# Import library untuk membaca gambar
import imageio.v2 as imageio

# Import numpy untuk operasi matriks dan perhitungan numerik
import numpy as np

# Import matplotlib untuk menampilkan gambar
import matplotlib.pyplot as plt



# 1. MEMBACA CITRA INPUT

# Membaca gambar dari file
image = imageio.imread('image_asli.jpg')

# Jika gambar berupa RGB, ubah ke grayscale
if len(image.shape) == 3:
    # Mengubah RGB ke grayscale dengan rata-rata channel
    image = np.mean(image, axis=2)


# 2. DETEKSI TEPI MENGGUNAKAN SOBEL

# Kernel Sobel arah horizontal (Gx)
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

# Kernel Sobel arah vertikal (Gy)
sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]])

# Menambahkan padding agar ukuran citra tetap
padded_image = np.pad(image, 1, mode='edge')

# Menyiapkan array untuk menyimpan hasil sobel
sobel_edge = np.zeros_like(image)

# Proses konvolusi Sobel
for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        # Mengambil area 3x3 di sekitar piksel
        region = padded_image[i:i+3, j:j+3]

        # Menghitung gradien Sobel arah X dan Y
        gx = np.sum(region * sobel_x)
        gy = np.sum(region * sobel_y)

        # Menghitung magnitude gradien
        sobel_edge[i, j] = np.sqrt(gx**2 + gy**2)

# Normalisasi hasil Sobel ke rentang 0 - 255
sobel_edge = np.clip(sobel_edge, 0, 255)



# 3. SEGMENTASI CITRA MENGGUNAKAN BASIC THRESHOLDING

# Menentukan nilai threshold (bisa disesuaikan)
threshold_value = 100

# Melakukan segmentasi:
# Jika nilai piksel >= threshold → putih (255)
# Jika < threshold → hitam (0)
segmented_image = np.where(sobel_edge >= threshold_value, 255, 0)


# 4. MENAMPILKAN HASIL

# Mengatur ukuran tampilan
plt.figure(figsize=(12, 4))

# Menampilkan citra grayscale
plt.subplot(1, 3, 1)
plt.title("Citra Grayscale")
plt.imshow(image, cmap='gray')
plt.axis('off')

# Menampilkan hasil deteksi tepi Sobel
plt.subplot(1, 3, 2)
plt.title("Deteksi Tepi Sobel")
plt.imshow(sobel_edge, cmap='gray')
plt.axis('off')

# Menampilkan hasil segmentasi thresholding
plt.subplot(1, 3, 3)
plt.title("Hasil Segmentasi Thresholding")
plt.imshow(segmented_image, cmap='gray')
plt.axis('off')

# Menampilkan seluruh hasil
plt.show()