#ifndef UTILITY_H
#define UTILITY_H

#include "../image/image.h"
#include <sstream>
#include <math.h>
#include <cmath>
#include <vector>
#include <opencv2/opencv.hpp>

class utility
{
    public:
        utility();
        virtual ~utility();
        static std::string intToString(int number);
        static int checkValue(int value);

        // ROI validation and helpers
        static bool isValidROI(int rows, int cols, int x, int y, int width, int height);

        // Simple Edge Detection (no OpenCV)
        // 7x7 Sobel edge detection with fixed threshold
        static void sobelEdge7x7ROI(image &src, image &tgt, int x, int y, int width, int height, int threshold);

        // Scale of edges (OpenCV allowed)
        // Gaussian smoothing + 5x5 Sobel
        static void gaussianSobel5x5ROI(image &src, image &tgt, int x, int y, int width, int height, float sigma, int threshold);

        // Otsu thresholding on gradient magnitude (OpenCV allowed)
        static void otsuEdgeROI(image &src, image &tgt, int x, int y, int width, int height);

        // Canny edge detection (OpenCV required)
        static void cannyEdgeROI(image &src, image &tgt, int x, int y, int width, int height, double threshold1, double threshold2);

        // HSV pathway analysis (OpenCV allowed)
        // channel: 'H', 'S', 'V', or 'A' for all
        static void hsvCannyROI(image &src, image &tgt, int x, int y, int width, int height, char channel, double threshold1, double threshold2);

        // Extra credit: Hough circle detection (OpenCV allowed)
        static void houghCirclesROI(image &src, image &tgt, int x, int y, int width, int height, double sigma, int useGaussian);

    private:
        // Helper: apply 7x7 Sobel kernel to grayscale image, return gradient magnitude
        static std::vector<std::vector<double>> computeSobel7x7(image &src, int x, int y, int width, int height);

        // Helper: apply 5x5 Sobel kernel, return gradient magnitude
        static std::vector<std::vector<double>> computeSobel5x5(cv::Mat &src, int x, int y, int width, int height);

        // Helper: linear min-max stretch of gradient magnitude to [0,255]
        static void stretchGradient(std::vector<std::vector<double>> &grad, image &tgt, int x, int y, int width, int height);
};

#endif
