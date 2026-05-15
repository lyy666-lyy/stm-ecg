/**
 * ============================================================
 * 阶段四：STM32 单片机 ECG AI 推理代码
 * ============================================================
 * 
 * 使用说明：
 * 1. 在 CubeMX 生成工程后，将以下代码添加到对应位置
 * 2. 本文件包含需要添加到 main.c 中的所有用户代码
 * 3. 注意保留 CubeMX 的 USER CODE BEGIN/END 标记
 * 
 * 工程配置要求 (CubeMX):
 *   - 芯片: STM32F411CEU6
 *   - CRC: 开启
 *   - USART1: 115200, 8N1, 开启全局中断
 *   - X-CUBE-AI: 导入 nano_ecg_model.h5, 网络命名为 "network"
 *   - Heap: 0x1000 (4KB), Stack: 0x2000 (8KB)
 */

/* ============================
 * USER CODE BEGIN Includes
 * ============================ */
#include <string.h>
#include <stdio.h>
#include "network.h"
#include "network_data.h"
/* USER CODE END Includes */


/* ============================
 * USER CODE BEGIN PV (Private Variables)
 * ============================ */

/* AI 网络句柄 */
static ai_handle network_handle = AI_HANDLE_NULL;

/* Activation 缓冲区 - 必须定义！模型推理时的中间计算数据存放于此 */
/* 大小由 Cube.AI 分析报告决定 (本模型为 4320 字节) */
AI_ALIGNED(4) static ai_u8 activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];

/* 输入输出缓冲区 */
static ai_float in_data[AI_NETWORK_IN_1_SIZE];   /* 250 个浮点数 */
static ai_float out_data[AI_NETWORK_OUT_1_SIZE];  /* 5 个类别概率 */

/* AI 缓冲区描述符 */
static ai_buffer *ai_input;
static ai_buffer *ai_output;

/* 串口接收相关 */
#define RX_DATA_SIZE  1000   /* 250 * sizeof(float) = 1000 字节 */
uint8_t rx_buffer[RX_DATA_SIZE];
volatile uint8_t rx_flag = 0;

/* 分类名称 (用于串口输出) */
const char* class_names[] = {"Normal", "SVE", "VE", "Fusion", "Paced"};

/* USER CODE END PV */


/* ============================
 * USER CODE BEGIN PFP (Private Function Prototypes)
 * ============================ */
static void AI_Init(void);
static void Run_ECG_Inference(void);
static void Normalize_Input(void);
/* USER CODE END PFP */


/* ============================
 * USER CODE BEGIN 0
 * ============================ */

/**
 * @brief  初始化 AI 网络
 * @note   调用前必须确保 CRC 外设已初始化 (MX_CRC_Init 已调用)
 */
static void AI_Init(void)
{
    ai_error err;
    
    /* 强制使能 CRC 时钟 (防止 reset 后 CRC 未就绪导致 type=48 code=18 错误) */
    __HAL_RCC_CRC_CLK_ENABLE();
    
    /* 创建网络实例 */
    err = ai_network_create(&network_handle, AI_NETWORK_DATA_CONFIG);
    if (err.type != AI_ERROR_NONE) {
        /* 初始化失败，打印错误详情 */
        uint8_t msg[64];
        int len = sprintf((char*)msg, "AI Init Err: type=%d code=%d\r\n", err.type, err.code);
        HAL_UART_Transmit(&huart1, (uint8_t*)msg, len, 100);
        while(1);
    }
    
    /* 初始化网络 (绑定权重和 activations 缓冲区) */
    const ai_network_params params = AI_NETWORK_PARAMS_INIT(
        AI_NETWORK_DATA_WEIGHTS(ai_network_data_weights_get()),
        AI_NETWORK_DATA_ACTIVATIONS(activations)
    );
    
    if (!ai_network_init(network_handle, &params)) {
        err = ai_network_get_error(network_handle);
        uint8_t msg[64];
        int len = sprintf((char*)msg, "AI Net Init Err: type=%d code=%d\r\n", err.type, err.code);
        HAL_UART_Transmit(&huart1, (uint8_t*)msg, len, 100);
        while(1);
    }
    
    /* 获取输入输出缓冲区指针 */
    ai_input = ai_network_inputs_get(network_handle, NULL);
    ai_output = ai_network_outputs_get(network_handle, NULL);
}

/**
 * @brief  对输入数据进行 Z-score 归一化
 *         注意：必须与 Python 训练时的预处理方式一致！
 */
static void Normalize_Input(void)
{
    float sum = 0.0f;
    float sum_sq = 0.0f;
    int i;
    
    /* 计算均值 */
    for (i = 0; i < AI_NETWORK_IN_1_SIZE; i++) {
        sum += in_data[i];
    }
    float mean = sum / AI_NETWORK_IN_1_SIZE;
    
    /* 计算标准差 */
    for (i = 0; i < AI_NETWORK_IN_1_SIZE; i++) {
        float diff = in_data[i] - mean;
        sum_sq += diff * diff;
    }
    float std = sqrtf(sum_sq / AI_NETWORK_IN_1_SIZE);
    if (std < 1e-6f) std = 1.0f;  /* 防止除零 */
    
    /* 归一化 */
    for (i = 0; i < AI_NETWORK_IN_1_SIZE; i++) {
        in_data[i] = (in_data[i] - mean) / std;
    }
}

/**
 * @brief  执行 AI 推理并发送结果
 */
static void Run_ECG_Inference(void)
{
    ai_i32 n_batch;
    
    /* 1. 将接收到的字节流转换为 float 数组 */
    memcpy(in_data, rx_buffer, RX_DATA_SIZE);
    
    /* 2. 数据归一化 (与 Python 训练时保持一致) */
    Normalize_Input();
    
    /* 3. 设置网络输入输出指针 */
    ai_input[0].data = AI_HANDLE_PTR(in_data);
    ai_output[0].data = AI_HANDLE_PTR(out_data);
    
    /* 4. 运行推理 */
    n_batch = ai_network_run(network_handle, &ai_input[0], &ai_output[0]);
    
    if (n_batch == 1) {
        /* 5. 找出概率最大的类别 */
        int best_class = 0;
        float max_prob = out_data[0];
        for (int i = 1; i < AI_NETWORK_OUT_1_SIZE; i++) {
            if (out_data[i] > max_prob) {
                max_prob = out_data[i];
                best_class = i;
            }
        }
        
        /* 6. 通过串口发送结果 */
        uint8_t tx_msg[64];
        int len = sprintf((char*)tx_msg, "RES:%d,%s,%.2f%%\r\n", 
                          best_class, class_names[best_class], max_prob * 100.0f);
        HAL_UART_Transmit(&huart1, tx_msg, len, 100);
    } else {
        uint8_t err_msg[] = "ERR:inference_failed\r\n";
        HAL_UART_Transmit(&huart1, err_msg, sizeof(err_msg)-1, 100);
    }
}

/**
 * @brief  串口接收完成回调函数
 */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART1) {
        rx_flag = 1;
    }
}

/* USER CODE END 0 */


/* ============================
 * 在 main() 函数中的代码:
 * ============================ */

/*
 * USER CODE BEGIN 2 (在 while 循环之前)
 */
// __HAL_RCC_CRC_CLK_ENABLE();  /* CRC 时钟使能 (已在 AI_Init 内部调用) */
// AI_Init();  /* 初始化 AI 网络 */
//
// /* 发送就绪消息 */
// uint8_t ready_msg[] = "ECG AI Ready! Waiting for data...\r\n";
// HAL_UART_Transmit(&huart1, ready_msg, sizeof(ready_msg)-1, 100);
//
// /* 开启第一次串口中断接收 */
// HAL_UART_Receive_IT(&huart1, rx_buffer, RX_DATA_SIZE);
/* USER CODE END 2 */

/* 
 * USER CODE BEGIN WHILE (主循环)
 */
// while (1)
// {
//     if (rx_flag == 1) {
//         rx_flag = 0;
//         Run_ECG_Inference();
//         /* 重新开启接收，准备下一组数据 */
//         HAL_UART_Receive_IT(&huart1, rx_buffer, RX_DATA_SIZE);
//     }
//     /* USER CODE END WHILE */
// }
