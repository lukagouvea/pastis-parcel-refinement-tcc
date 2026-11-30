import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from parcel_hrnet.data import select_temporal_image, temporal_settings, temporal_metadata, PastisDataset
from parcel_hrnet.engine import export_prediction
from parcel_segrefiner.data import SegRefinerDataset
from parcel_segrefiner.training import validate_config


class MedianTests(unittest.TestCase):
    def test_odd_series_median_does_not_pick_first_date(self):
        series=np.stack([np.full((10,2,2),99),np.full((10,2,2),1),np.full((10,2,2),5)])
        np.testing.assert_array_equal(select_temporal_image(series,'median'),np.full((10,2,2),5))
        np.testing.assert_array_equal(select_temporal_image(series,'first'),np.full((10,2,2),99))

    def test_even_series_keeps_fractional_middle_average(self):
        series=np.stack([np.full((10,2,2),1),np.full((10,2,2),4)])
        result=select_temporal_image(series,'median')
        self.assertEqual(result.dtype,np.float32)
        np.testing.assert_array_equal(result,np.full((10,2,2),2.5))

    def test_empty_nonfinite_and_wrong_band_count_are_rejected(self):
        for series in (np.zeros((0,10,2,2)),np.zeros((3,3,2,2)),np.full((2,10,2,2),np.nan)):
            with self.assertRaises(ValueError):select_temporal_image(series,'median')

    def test_mode_configuration_does_not_label_median_as_timestamp_zero(self):
        self.assertEqual(temporal_settings({}),'first')
        self.assertEqual(temporal_settings({'temporal_mode':'median','timestamp_index':None}),'median')
        with self.assertRaises(ValueError):temporal_settings({'temporal_mode':'median','timestamp_index':0})
        info=temporal_metadata('median',[20180101,20180201])
        self.assertIsNone(info['timestamp_index'])
        self.assertEqual(info['timestamp_count'],2)
        self.assertEqual(info['source_dates'],[20180101,20180201])

    def test_median_export_preserves_dates_and_no_single_timestamp_index(self):
        with tempfile.TemporaryDirectory() as folder:
            provenance={'folds':{'train':[1,2,3],'val':[4],'test':[5]},'temporal_mode':'median'}
            export_prediction(folder,7,5,'median',np.ones((2,2),dtype=np.uint8),np.ones((3,2,2))/3,provenance,source_dates=[20180101,20180201])
            meta=json.loads((Path(folder)/'metadata/7.json').read_text())
            self.assertEqual(meta['temporal_mode'],'median')
            self.assertIsNone(meta['timestamp_index'])
            self.assertEqual(meta['timestamp_count'],2)

    def test_segrefiner_accepts_median_configuration(self):
        root=Path(__file__).resolve().parents[1]
        c=json.loads((root/'configs/segrefiner_hrnet.json').read_text())
        validate_config({**c,'temporal_mode':'median','timestamp_index':None})

    def test_shared_cache_rejects_temporal_mismatch_and_rgb_uses_cached_median(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            for name in ('images','targets'):(p/'inputs'/name).mkdir(parents=True)
            (p/'inputs/manifest.json').write_text(json.dumps({'temporal_mode':'median','rows':[]}))
            image=np.broadcast_to(np.array([[1,5],[9,17]],dtype=np.float32),(10,2,2)).copy()
            np.save(p/'inputs/images/1.npy',image)
            np.save(p/'inputs/targets/1.npy',np.ones((2,2),dtype=np.uint8))
            base=p/'coarse/official_out_of_fold'
            for name in ('masks','probabilities'):(base/name).mkdir(parents=True)
            np.save(base/'masks/1.npy',np.ones((2,2),dtype=np.uint8))
            np.save(base/'probabilities/1.npy',np.ones((3,2,2))/3)
            rows=[{'patch_id':1,'fold':5,'dates':[20180101,20180201]}]
            with self.assertRaises(ValueError):PastisDataset(p,rows,np.zeros(10),np.ones(10),p/'inputs',temporal_mode='first')
            ds=PastisDataset(p,rows,np.zeros(10),np.ones(10),p/'inputs',temporal_mode='median')
            np.testing.assert_array_equal(ds[0]['image'].numpy(),image)
            sample=SegRefinerDataset(p,rows,temporal_mode='median').native(0)
            self.assertEqual(sample['metadata']['temporal_mode'],'median')
            self.assertIsNone(sample['metadata']['timestamp_index'])
            low,high=np.percentile(image[[2,1,0]],[2,98],axis=(1,2),keepdims=True)
            expected=np.clip((image[[2,1,0]]-low)/(high-low),0,1).astype(np.float32)
            np.testing.assert_array_equal(sample['image'].numpy(),expected)


if __name__=='__main__':unittest.main()
