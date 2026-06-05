HW3 - Edge Detection and OpenCV
Leonardo Lujan
CAI 4842 - Image Processing Fundamentals

==============================================================================
ARCHITECTURE
==============================================================================

HW3/
    iptools/
        image/      - image class files (image.h, image.cpp)
        utility/    - algorithm implementations (utility.h, utility.cpp)
        lib/        - compiled static library
    project/
        bin/        - compiled executables
        iptool.cpp  - main program
        parameters_global.txt  - global parameter file (all functions)
        parameters_local.txt   - local parameter file (each function individually)

==============================================================================
INSTALLATION
==============================================================================

Requirements:
- OpenCV 4.x (tested with 4.6.0)
- g++ compiler

On Linux (grad server):
1. Navigate to HW3/iptools directory:
   cd ~/HW3/iptools
2. Compile the library:
   make clean
   make
3. Navigate to HW3/project directory:
   cd ~/HW3/project
4. Compile the main program:
   make clean

==============================================================================
RUNNING THE PROGRAM
==============================================================================

Usage:
   cd ~/HW3/project
   ./bin/iptool parameters_global.txt
   ./bin/iptool parameters_local.txt

Parameter file format:
   source output #roi x y width height function [params]

   source  - input image filename (.pgm or .ppm)
   output  - output image filename
   #roi    - number of ROIs to process (1-10)
   x       - ROI top-left row coordinate
   y       - ROI top-left column coordinate
   width   - ROI width in pixels (minimum 100)
   height  - ROI height in pixels (minimum 100)
   function - name of operation to apply
   [params] - function-specific parameters

==============================================================================
IMPLEMENTED FUNCTIONS
==============================================================================

1. sobelEdge - 7x7 Sobel edge detection (no OpenCV)
   Parameters: threshold (integer, 0-255)
   Description: Applies 7x7 Sobel operator to compute gradient magnitude,
                stretches result using linear min-max normalization,
                applies fixed threshold to produce binary edge map.
   Example: baboon.pgm output.pgm 1 100 100 100 100 sobelEdge 100

2. gaussianSobel - Gaussian smoothing + 5x5 Sobel (OpenCV for Gaussian only)
   Parameters: sigma (float), threshold (integer, 0-255)
   Description: Applies Gaussian blur with specified sigma, then applies
                5x5 Sobel operator in pure C++. Use sigma=0 for no blur.
                Demonstrates scale-of-edges concept.
   Example: baboon.pgm output.pgm 1 100 100 100 100 gaussianSobel 2.0 100

3. otsuEdge - Otsu thresholding on gradient magnitude (OpenCV)
   Parameters: none
   Description: Computes gradient magnitude using Sobel, normalizes to
                [0,255], applies Otsu automatic thresholding via OpenCV.
   Example: baboon.pgm output.pgm 1 100 100 100 100 otsuEdge

4. cannyEdge - Canny edge detection (OpenCV)
   Parameters: threshold1 (float), threshold2 (float)
   Description: Applies OpenCV Canny edge detector with hysteresis
                thresholds threshold1 and threshold2.
   Example: baboon.pgm output.pgm 1 100 100 100 100 cannyEdge 50 150

5. hsvCanny - HSV channel Canny analysis (OpenCV)
   Parameters: channel (H/S/V/A), threshold1 (float), threshold2 (float)
   Description: Converts color image to HSV, applies Canny to specified
                channel. Use A for all channels combined.
                Requires color .ppm input image.
   channel values:
       H - Hue channel
       S - Saturation channel
       V - Value channel
       A - All channels combined
   Example: peppers.ppm output.pgm 1 100 100 100 100 hsvCanny V 50 150

6. houghCircles - Circle Hough transform (OpenCV) - Extra Credit
   Parameters: useGaussian (0 or 1), sigma (float)
   Description: Detects non-intersecting circles in ROI using Hough
                transform. Optional Gaussian smoothing controlled by
                useGaussian parameter (1=apply, 0=skip).
                Reports detected circle count and shows overlay on output.
   Example: coins.pgm output.pgm 1 0 0 300 200 houghCircles 1 2.0

==============================================================================
INPUT IMAGES
==============================================================================

Grayscale images (.pgm):
   - baboon.pgm       (512x512) - standard test image
   - Cow_Image_Normal.pgm      - second test image
   - coins.pgm        (768x502) - used for Hough circle detection

Color images (.ppm):
   - peppers.ppm      (225x225) - used for HSV channel analysis

==============================================================================
AI USAGE
==============================================================================

This assignment was completed with assistance from Claude (Anthropic, Sonnet 4.6).
AI was used for:
- Code generation for edge detection algorithms
- Debugging compilation errors
- Implementation of OpenCV functions
- Creating parameter files and documentation

All code has been reviewed, tested, and understood by the student.

==============================================================================
CONTACT
==============================================================================

Leonardo Lujan
Department of Computer Science and Engineering
University of South Florida
Tampa, Florida, USA
