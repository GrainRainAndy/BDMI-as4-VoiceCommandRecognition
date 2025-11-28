import torch.nn as nn
from transformers import ASTConfig, ASTForAudioClassification


class ASTClassifier(nn.Module):
    def __init__(self, config):
        super(ASTClassifier, self).__init__()

        self.num_classes = config['num_classes']
        model_name = config['model']['name']

        # 加载预训练 AST
        self.ast = ASTForAudioClassification.from_pretrained(
            model_name,
            num_labels=self.num_classes,
            ignore_mismatched_sizes=True
        )

    def forward(self, x):
        # x shape coming from loader: [Batch, 1, Height, Width]
        # AST 模型期望 input_values shape: [Batch, Time, Freq] 也就是 [Batch, Width, Height]

        # 1. 去掉 channel 维度 [Batch, 1, H, W] -> [Batch, H, W]
        x = x.squeeze(1)

        # 2. 交换 H 和 W 维度 [Batch, H, W] -> [Batch, W, H]
        x = x.transpose(1, 2)

        # 3. 前向传播
        outputs = self.ast(input_values=x)

        return outputs.logits


class ResizedASTClassifier(nn.Module):
    def __init__(self, config):
        super(ResizedASTClassifier, self).__init__()

        self.num_classes = config['num_classes']
        model_name = config['model']['name']

        ast_config = ASTConfig.from_pretrained(model_name)

        # 覆盖默认的输入尺寸配置
        target_height = config['data']['input_height']  # 224
        target_width = config['data']['input_width']  # 224

        print(f"--> Overriding AST config: max_length={target_width}, num_mel_bins={target_height}")

        ast_config.max_length = target_width
        ast_config.num_mel_bins = target_height
        ast_config.num_labels = self.num_classes

        # 使用修改后的配置加载模型
        self.ast = ASTForAudioClassification.from_pretrained(
            model_name,
            config=ast_config,
            ignore_mismatched_sizes=True
        )

    def forward(self, x):
        x = x.squeeze(1)
        x = x.transpose(1, 2)
        outputs = self.ast(input_values=x)

        return outputs.logits
