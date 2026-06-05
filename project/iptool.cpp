#include "../iptools/core.h"
#include <iostream>
#include <sstream>
#include <string>
#include <cstring>

using namespace std;

#define MAXLEN 4096

int main(int argc, char** argv) {
    image src, tgt;
    FILE *fp;
    char str[MAXLEN];
    char outfile[MAXLEN];
    char srcfile[MAXLEN];

    if (argc < 2) {
        fprintf(stderr, "Usage: %s parameter_file\n", argv[0]);
        exit(1);
    }

    if ((fp = fopen(argv[1], "r")) == NULL) {
        fprintf(stderr, "Cannot open file: %s\n", argv[1]);
        exit(1);
    }

    while (fgets(str, MAXLEN, fp) != NULL) {
        // skip comments and empty lines
        if (str[0] == '#' || str[0] == '\n') continue;

        stringstream ss(str);
        string function;

        // read source and output filenames
        ss >> srcfile >> outfile;

        // read number of ROIs
        int numROIs;
        ss >> numROIs;

        // read source image
        src.read(srcfile);

        // initialize target as copy of source
        tgt.resize(src.getNumberOfRows(), src.getNumberOfColumns());
        for (int i = 0; i < src.getNumberOfRows(); i++) {
            for (int j = 0; j < src.getNumberOfColumns(); j++) {
                tgt.setPixel(i, j, src.getPixel(i, j));
                tgt.setPixel(i, j, RED,   src.getPixel(i, j, RED));
                tgt.setPixel(i, j, GREEN, src.getPixel(i, j, GREEN));
                tgt.setPixel(i, j, BLUE,  src.getPixel(i, j, BLUE));
            }
        }

        // process each ROI
        for (int r = 0; r < numROIs; r++) {
            int x, y, width, height;
            ss >> x >> y >> width >> height >> function;

            // validate ROI
            if (!utility::isValidROI(src.getNumberOfRows(), src.getNumberOfColumns(), x, y, width, height)) {
                fprintf(stderr, "Warning: Invalid ROI %d (x=%d, y=%d, w=%d, h=%d)\n", r+1, x, y, width, height);
                continue;
            }

            // sobelEdge: 7x7 Sobel with fixed threshold
            // format: sobelEdge threshold
            if (function == "sobelEdge") {
                int threshold;
                ss >> threshold;
                utility::sobelEdge7x7ROI(src, tgt, x, y, width, height, threshold);
                printf("Applied sobelEdge (T=%d) to ROI (%d,%d) %dx%d\n", threshold, x, y, width, height);
            }

            // gaussianSobel: Gaussian smoothing + 5x5 Sobel
            // format: gaussianSobel sigma threshold
            else if (function == "gaussianSobel") {
                float sigma;
                int threshold;
                ss >> sigma >> threshold;
                utility::gaussianSobel5x5ROI(src, tgt, x, y, width, height, sigma, threshold);
                printf("Applied gaussianSobel (sigma=%.1f, T=%d) to ROI (%d,%d) %dx%d\n", sigma, threshold, x, y, width, height);
            }

            // otsuEdge: Otsu thresholding on gradient magnitude
            // format: otsuEdge
            else if (function == "otsuEdge") {
                utility::otsuEdgeROI(src, tgt, x, y, width, height);
                printf("Applied otsuEdge to ROI (%d,%d) %dx%d\n", x, y, width, height);
            }

            // cannyEdge: Canny edge detection
            // format: cannyEdge threshold1 threshold2
            else if (function == "cannyEdge") {
                double t1, t2;
                ss >> t1 >> t2;
                utility::cannyEdgeROI(src, tgt, x, y, width, height, t1, t2);
                printf("Applied cannyEdge (T1=%.1f, T2=%.1f) to ROI (%d,%d) %dx%d\n", t1, t2, x, y, width, height);
            }

            // hsvCanny: HSV channel Canny analysis
            // format: hsvCanny channel threshold1 threshold2
            // channel: H, S, V, or A (all)
            else if (function == "hsvCanny") {
                string channel;
                double t1, t2;
                ss >> channel >> t1 >> t2;
                utility::hsvCannyROI(src, tgt, x, y, width, height, channel[0], t1, t2);
                printf("Applied hsvCanny (channel=%s, T1=%.1f, T2=%.1f) to ROI (%d,%d) %dx%d\n", channel.c_str(), t1, t2, x, y, width, height);
            }

            // houghCircles: circle detection (extra credit)
            // format: houghCircles useGaussian sigma
            else if (function == "houghCircles") {
                int useGaussian;
                double sigma;
                ss >> useGaussian >> sigma;
                utility::houghCirclesROI(src, tgt, x, y, width, height, sigma, useGaussian);
                printf("Applied houghCircles (gaussian=%d, sigma=%.1f) to ROI (%d,%d) %dx%d\n", useGaussian, sigma, x, y, width, height);
            }

            else {
                printf("Unknown function: %s\n", function.c_str());
            }
        }

        // save output image
        tgt.save(outfile);
        printf("Saved output to: %s\n\n", outfile);
    }

    fclose(fp);
    return 0;
}
