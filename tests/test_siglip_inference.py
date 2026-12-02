import unittest
from unittest import mock
import torch
import numpy as np
import pandas as pd
from types import SimpleNamespace

import src.extract_vision_embeddings_p2 as ev2

class TestSigLIPInference(unittest.TestCase):
    def setUp(self):
        # sample with dummy image paths
        self.samples = [{
            "sample_id": "sample1",
            "video_id": "vid1",
            "image_paths": ["path/frame0.jpg", "path/frame1.jpg"]
        }]

    @mock.patch('pathlib.Path.is_file', return_value=True)
    @mock.patch('PIL.Image.open')
    @mock.patch('src.extract_vision_embeddings_p2.get_processor_and_model')
    def test_siglip_calls_get_image_features(self, mock_get_pm, mock_image_open, mock_is_file):
        # Mock image open to return an object with convert method
        dummy_image = mock.Mock()
        dummy_image.convert.return_value = dummy_image
        mock_image_open.return_value.__enter__.return_value = dummy_image

        # Dummy processor that ignores images and returns a tensor dict
        class DummyProcessor:
            def __call__(self, images, return_tensors=None):
                # Return a dict with dummy pixel values tensor of shape (2,3,224,224)
                return {"pixel_values": torch.randn(2, 3, 224, 224)}
        dummy_processor = DummyProcessor()

        # Dummy model with get_image_features method
        dummy_output = SimpleNamespace(pooler_output=torch.randn(2, 768))
        dummy_model = mock.Mock()
        dummy_model.get_image_features.return_value = dummy_output

        mock_get_pm.return_value = (dummy_processor, dummy_model)

        df = ev2.extract_embeddings(self.samples, model_name="siglip", aggregation="mean")
        # Ensure get_image_features was called
        dummy_model.get_image_features.assert_called_once()
        # Check dataframe structure
        self.assertIn('embedding', df.columns)
        import json
        embedding_vec = json.loads(df.loc[0, 'embedding'])
        self.assertEqual(len(embedding_vec), 768)

if __name__ == '__main__':
    unittest.main()
