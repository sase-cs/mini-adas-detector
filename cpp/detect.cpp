#include <iostream>
#include <opencv2/opencv.hpp>

int main(int argc, char **argv)
{
    // arguments: model path and image path
    if (argc < 3)
    {
        std::cout << "usage: detect <model.onnx> <image>\n";
        return 1;
    }

    // load model
    cv::dnn::Net net = cv::dnn::readNetFromONNX(argv[1]);

    cv::Mat img = cv::imread(argv[2]);
    if (img.empty())
    {
        std::cout << "could not read image\n";
        return 1;
    }

    // letterbox : resize keeping the format ratio + grey padding
    float scale = std::min(640.0f / img.cols, 640.0f / img.rows);
    int new_w = std::round(img.cols * scale);
    int new_h = std::round(img.rows * scale);

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h));

    int pad_w = 640 - new_w;
    int pad_h = 640 - new_h;
    int left = pad_w / 2;
    int top = pad_h / 2;

    // use pad_h - top in case new dimension are odd
    cv::Mat boxed;
    cv::copyMakeBorder(resized, boxed, top, pad_h - top, left, pad_w - left, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // blob: scale 0-1, BGR -> RGB, HWC -> 1x3x640x640
    cv::Mat blob = cv::dnn::blobFromImage(boxed, 1.0 / 255.0, cv::Size(640, 640), cv::Scalar(), true, false);

    // run the model and print result
    net.setInput(blob);
    cv::Mat out = net.forward();

    std::cout << "image: " << img.cols << "x" << img.rows << "\n";
    std::cout << "scale: " << scale << " left: " << left << " top: " << top << "\n";
    std::cout << "blob: " << blob.size[0] << " " << blob.size[1] << " "
              << blob.size[2] << " " << blob.size[3] << "\n";
    std::cout << "output: " << out.size[0] << " " << out.size[1] << " "
              << out.size[2] << "\n";

    cv::imwrite("letterbox.jpg", boxed);
    return 0;
}