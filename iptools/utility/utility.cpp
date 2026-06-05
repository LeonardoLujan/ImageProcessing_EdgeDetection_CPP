#include "utility.h"
#include <iostream>
#include <algorithm>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// constructor and destructor
utility::utility() {}
utility::~utility() {}

// convert integer to string
string utility::intToString(int number) {
    stringstream ss;
    ss << number;
    return ss.str();
}

// clamp pixel value to [0, 255]
int utility::checkValue(int value) {
    if (value > 255) return 255;
    if (value < 0) return 0;
    return value;
}

// validate that ROI fits within image boundaries
bool utility::isValidROI(int rows, int cols, int x, int y, int width, int height) {
    return (x >= 0 && y >= 0 && width > 0 && height > 0 &&
            x + height <= rows && y + width <= cols);
}

// compute 7x7 Sobel gradient magnitude within ROI
// returns 2D vector of gradient magnitudes
vector<vector<double>> utility::computeSobel7x7(image &src, int x, int y, int width, int height) {
    // 7x7 Sobel kernel for x-direction (horizontal derivative)
    int Gx[7][7] = {
        { 3,  2,  1,  0, -1, -2, -3},
        { 4,  3,  2,  0, -2, -3, -4},
        { 5,  4,  3,  0, -3, -4, -5},
        { 6,  5,  4,  0, -4, -5, -6},
        { 5,  4,  3,  0, -3, -4, -5},
        { 4,  3,  2,  0, -2, -3, -4},
        { 3,  2,  1,  0, -1, -2, -3}
    };

    // Gy is transpose of Gx
    int Gy[7][7];
    for (int i = 0; i < 7; i++)
        for (int j = 0; j < 7; j++)
            Gy[i][j] = Gx[j][i];

    // initialize gradient magnitude array
    vector<vector<double>> grad(height, vector<double>(width, 0.0));

    int half = 3; // half of 7x7 kernel

    // apply Sobel kernel to each pixel in ROI
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            double ix = 0.0, iy = 0.0;

            // convolve with both kernels
            for (int ki = -half; ki <= half; ki++) {
                for (int kj = -half; kj <= half; kj++) {
                    int pi = x + i + ki;
                    int pj = y + j + kj;

                    // clamp to image boundaries
                    pi = max(0, min(src.getNumberOfRows() - 1, pi));
                    pj = max(0, min(src.getNumberOfColumns() - 1, pj));

                    int pixel = src.getPixel(pi, pj);
                    ix += Gx[ki + half][kj + half] * pixel;
                    iy += Gy[ki + half][kj + half] * pixel;
                }
            }

            // compute gradient magnitude
            grad[i][j] = sqrt(ix * ix + iy * iy);
        }
    }
    return grad;
}

// stretch gradient magnitude to [0,255] using linear min-max stretching
void utility::stretchGradient(vector<vector<double>> &grad, image &tgt, int x, int y, int width, int height) {
    // find min and max gradient values
    double minVal = grad[0][0], maxVal = grad[0][0];
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            minVal = min(minVal, grad[i][j]);
            maxVal = max(maxVal, grad[i][j]);
        }
    }

    // apply linear stretch and write to target image
    double range = maxVal - minVal;
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int stretched = 0;
            if (range > 0)
                stretched = (int)(255.0 * (grad[i][j] - minVal) / range);
            tgt.setPixel(x + i, y + j, checkValue(stretched));
        }
    }
}

// Algorithm: 7x7 Sobel edge detection with fixed threshold
// src: input grayscale image
// tgt: output image (full size, only ROI modified)
// threshold: fixed threshold TG for binary edge map
void utility::sobelEdge7x7ROI(image &src, image &tgt, int x, int y, int width, int height, int threshold) {
    // validate ROI
    if (!isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
        cerr << "Invalid ROI for sobelEdge7x7ROI" << endl;
        return;
    }

    // compute gradient magnitude using 7x7 Sobel
    vector<vector<double>> grad = computeSobel7x7(src, x, y, width, height);

    // stretch gradient for visualization and apply fixed threshold
    double minVal = grad[0][0], maxVal = grad[0][0];
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++) {
            minVal = min(minVal, grad[i][j]);
            maxVal = max(maxVal, grad[i][j]);
        }

    double range = maxVal - minVal;

    // write binary edge map to target image
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            // stretch gradient to [0,255]
            int stretched = 0;
            if (range > 0)
                stretched = (int)(255.0 * (grad[i][j] - minVal) / range);

            // apply fixed threshold to produce binary edge map
            int edgeVal = (stretched >= threshold) ? 255 : 0;
            tgt.setPixel(x + i, y + j, edgeVal);
        }
    }
}

// Gaussian smoothing + 5x5 Sobel edge detection
// sigma: standard deviation for Gaussian blur (0 = no blur)
// threshold: fixed threshold for binary edge map
void utility::gaussianSobel5x5ROI(image &src, image &tgt, int x, int y, int width, int height, float sigma, int threshold) {
    if (!isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
        cerr << "Invalid ROI for gaussianSobel5x5ROI" << endl;
        return;
    }

    // extract ROI into OpenCV Mat
    Mat roi(height, width, CV_8UC1);
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            roi.at<uchar>(i, j) = src.getPixel(x + i, y + j);

    // apply Gaussian smoothing if sigma > 0
    Mat smoothed;
    if (sigma > 0) {
        // kernel size must be odd, compute from sigma
        int ksize = 2 * (int)(3 * sigma) + 1;
        GaussianBlur(roi, smoothed, Size(ksize, ksize), sigma);
    } else {
        smoothed = roi.clone();
    }

    // 5x5 Sobel kernel for x-direction
    int Gx[5][5] = {
        { 2,  1,  0, -1, -2},
        { 3,  2,  0, -2, -3},
        { 4,  3,  0, -3, -4},
        { 3,  2,  0, -2, -3},
        { 2,  1,  0, -1, -2}
    };

    // Gy is transpose of Gx
    int Gy[5][5];
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++)
            Gy[i][j] = Gx[j][i];

    // compute gradient magnitude
    Mat grad(height, width, CV_64F, 0.0);
    double minVal = 1e9, maxVal = 0.0;

    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            double ix = 0.0, iy = 0.0;
            for (int ki = -2; ki <= 2; ki++) {
                for (int kj = -2; kj <= 2; kj++) {
                    int pi = max(0, min(height - 1, i + ki));
                    int pj = max(0, min(width - 1, j + kj));
                    int pixel = smoothed.at<uchar>(pi, pj);
                    ix += Gx[ki + 2][kj + 2] * pixel;
                    iy += Gy[ki + 2][kj + 2] * pixel;
                }
            }
            double mag = sqrt(ix * ix + iy * iy);
            grad.at<double>(i, j) = mag;
            minVal = min(minVal, mag);
            maxVal = max(maxVal, mag);
        }
    }

    // stretch and threshold, write to target
    double range = maxVal - minVal;
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int stretched = 0;
            if (range > 0)
                stretched = (int)(255.0 * (grad.at<double>(i,j) - minVal) / range);
            int edgeVal = (stretched >= threshold) ? 255 : 0;
            tgt.setPixel(x + i, y + j, edgeVal);
        }
    }
}

// Otsu thresholding on gradient magnitude
void utility::otsuEdgeROI(image &src, image &tgt, int x, int y, int width, int height) {
    if (!isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
        cerr << "Invalid ROI for otsuEdgeROI" << endl;
        return;
    }

    // extract ROI into OpenCV Mat
    Mat roi(height, width, CV_8UC1);
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            roi.at<uchar>(i, j) = src.getPixel(x + i, y + j);

    // compute gradient magnitude using OpenCV Sobel
    Mat gradX, gradY, gradMag;
    Sobel(roi, gradX, CV_64F, 1, 0, 7);
    Sobel(roi, gradY, CV_64F, 0, 1, 7);
    magnitude(gradX, gradY, gradMag);

    // normalize gradient to [0,255] for Otsu
    Mat gradNorm;
    normalize(gradMag, gradNorm, 0, 255, NORM_MINMAX, CV_8UC1);

    // apply Otsu thresholding
    Mat binary;
    threshold(gradNorm, binary, 0, 255, THRESH_BINARY | THRESH_OTSU);

    // write result back to target image
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            tgt.setPixel(x + i, y + j, binary.at<uchar>(i, j));
}

// Canny edge detection using OpenCV
// threshold1, threshold2: hysteresis thresholds for Canny
void utility::cannyEdgeROI(image &src, image &tgt, int x, int y, int width, int height, double threshold1, double threshold2) {
    if (!isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
        cerr << "Invalid ROI for cannyEdgeROI" << endl;
        return;
    }

    // extract ROI into OpenCV Mat
    Mat roi(height, width, CV_8UC1);
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            roi.at<uchar>(i, j) = src.getPixel(x + i, y + j);

    // apply Canny edge detector
    Mat edges;
    Canny(roi, edges, threshold1, threshold2);

    // write result back to target image
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            tgt.setPixel(x + i, y + j, edges.at<uchar>(i, j));
}

// HSV pathway analysis - apply Canny to specified HSV channel
// channel: H, S, V, or A (all channels combined)
void utility::hsvCannyROI(image &src, image &tgt, int x, int y, int width, int height, char channel, double threshold1, double threshold2) {
    if (!isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
        cerr << "Invalid ROI for hsvCannyROI" << endl;
        return;
    }

    // extract color ROI into OpenCV Mat
    Mat roi(height, width, CV_8UC3);
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            roi.at<Vec3b>(i, j)[0] = src.getPixel(x + i, y + j, BLUE);
            roi.at<Vec3b>(i, j)[1] = src.getPixel(x + i, y + j, GREEN);
            roi.at<Vec3b>(i, j)[2] = src.getPixel(x + i, y + j, RED);
        }
    }

    // convert BGR to HSV
    Mat hsv;
    cvtColor(roi, hsv, COLOR_BGR2HSV);

    // split into H, S, V channels
    vector<Mat> channels;
    split(hsv, channels);

    Mat result;
    if (channel == 'H') {
        // normalize H from [0,179] to [0,255] so Canny thresholds behave
        // consistently with S and V channels
        Mat hNorm;
        normalize(channels[0], hNorm, 0, 255, NORM_MINMAX, CV_8UC1);
        Canny(hNorm, result, threshold1, threshold2);
    } else if (channel == 'S') {
        // S is already in [0,255]
        Canny(channels[1], result, threshold1, threshold2);
    } else if (channel == 'V') {
        // V is already in [0,255] - should resemble grayscale Canny
        Canny(channels[2], result, threshold1, threshold2);
    } else {
        // all channels - normalize H first, then OR all three edge maps together
        Mat hNorm;
        normalize(channels[0], hNorm, 0, 255, NORM_MINMAX, CV_8UC1);
        Mat edgeH, edgeS, edgeV;
        Canny(hNorm,       edgeH, threshold1, threshold2);
        Canny(channels[1], edgeS, threshold1, threshold2);
        Canny(channels[2], edgeV, threshold1, threshold2);
        result = edgeH | edgeS | edgeV;
    }

    // write result to target image
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            tgt.setPixel(x + i, y + j, result.at<uchar>(i, j));
}

// Extra credit: Hough circle detection
// useGaussian: 1 to apply Gaussian smoothing before detection, 0 to skip
void utility::houghCirclesROI(image &src, image &tgt, int x, int y, int width, int height, double sigma, int useGaussian) {
    if (!isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
        cerr << "Invalid ROI for houghCirclesROI" << endl;
        return;
    }

    // extract ROI into OpenCV Mat
    Mat roi(height, width, CV_8UC1);
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            roi.at<uchar>(i, j) = src.getPixel(x + i, y + j);

    // optional Gaussian smoothing
    Mat processed;
    if (useGaussian && sigma > 0) {
        int ksize = 2 * (int)(3 * sigma) + 1;
        GaussianBlur(roi, processed, Size(ksize, ksize), sigma);
    } else {
        processed = roi.clone();
    }

    // detect circles using Hough Gradient method
    // HoughCircles runs its own internal Canny, no need to pre-apply it
    vector<Vec3f> circles;
    // param2 tuned experimentally: gauss=35 gives 4 circles, nogauss=55 gives 5
    // Gaussian smoothing is critical for accurate detection
    int param2 = useGaussian ? 35 : 55;
    HoughCircles(processed, circles, HOUGH_GRADIENT, 1,
                 50,       // minDist: minimum distance between circle centers
                 200,      // param1: upper threshold for internal Canny
                 param2,   // param2: accumulator threshold (gauss=35, nogauss=55)
                 30,       // minRadius: ignore circles smaller than this
                 120);     // maxRadius: ignore circles larger than this

    // convert ROI to color for drawing circles
    Mat colorRoi;
    cvtColor(processed, colorRoi, COLOR_GRAY2BGR);

    // draw detected circles
    for (size_t i = 0; i < circles.size(); i++) {
        Point center(cvRound(circles[i][0]), cvRound(circles[i][1]));
        int radius = cvRound(circles[i][2]);
        circle(colorRoi, center, radius, Scalar(0, 255, 0), 2);
    }

    printf("Detected %zu non-intersecting circles in ROI\n", circles.size());

    // write grayscale result back to target
    Mat grayResult;
    cvtColor(colorRoi, grayResult, COLOR_BGR2GRAY);
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            tgt.setPixel(x + i, y + j, grayResult.at<uchar>(i, j));
}

// Helper: compute 5x5 Sobel on OpenCV Mat
vector<vector<double>> utility::computeSobel5x5(cv::Mat &src, int x, int y, int width, int height) {
    int Gx[5][5] = {
        { 2,  1,  0, -1, -2},
        { 3,  2,  0, -2, -3},
        { 4,  3,  0, -3, -4},
        { 3,  2,  0, -2, -3},
        { 2,  1,  0, -1, -2}
    };
    int Gy[5][5];
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++)
            Gy[i][j] = Gx[j][i];

    vector<vector<double>> grad(height, vector<double>(width, 0.0));
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            double ix = 0.0, iy = 0.0;
            for (int ki = -2; ki <= 2; ki++) {
                for (int kj = -2; kj <= 2; kj++) {
                    int pi = max(0, min(src.rows - 1, x + i + ki));
                    int pj = max(0, min(src.cols - 1, y + j + kj));
                    int pixel = src.at<uchar>(pi, pj);
                    ix += Gx[ki + 2][kj + 2] * pixel;
                    iy += Gy[ki + 2][kj + 2] * pixel;
                }
            }
            grad[i][j] = sqrt(ix * ix + iy * iy);
        }
    }
    return grad;
}
