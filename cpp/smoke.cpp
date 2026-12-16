#include <iostream>
#include <opencv2/dnn.hpp>

int main(int argc, char **argv)
{
    // model path from command line
    if (argc < 2)
    {
        std::cout << "usage: smoke <model.onnx>\n";
        return 1;
    }

    // load ONNX model
    cv::dnn::Net net = cv::dnn::readNetFromONNX(argv[1]);

    // dummy input: batch 1, 3 channels, 640x640, all zeros
    cv::Mat blob(std::vector<int>{1, 3, 640, 640}, CV_32F, cv::Scalar(0));

    // run the model
    net.setInput(blob);
    cv::Mat out = net.forward();

    // print output shape
    std::cout << out.dims << "\n";
    for (int i = 0; i < out.dims; i++)
    {
        std::cout << out.size[i] << " ";
    }

    std::cout << "\n";
    return 0;
}
