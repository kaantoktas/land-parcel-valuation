/**** Google Earth Engine Code Editor script
 * Step 2: export every remote-sensing feature layer ONCE as GeoTIFF.
 * Download the files from Google Drive (folder GEE_landvalue) into data/features/rasters/.
 * The web application then works offline; GEE is never called while the app runs.
 *
 * Output names must match config.yaml -> features.rasters / landcover_raster.
 ****/
var IL = 'Bursa', ILCE = 'Inegol';
var CRS = 'EPSG:32635';                 // UTM 35N (İnegöl)
var START = '2026-04-01', END = '2026-10-31';   // TODO: recent leaf-on period
var FOLDER = 'GEE_landvalue';

var aoi = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM1_NAME', IL)).filter(ee.Filter.eq('ADM2_NAME', ILCE));
// Same rectangle as config.yaml -> study_area.bbox (district + margin, so 100 m buffers at the edge are complete)
var region = ee.Geometry.Rectangle([29.23, 39.82, 29.81, 40.22]);

// ---- Sentinel-2 indices (median composite, cloud-masked with SCL) -------------------
function maskS2(img) {
  var scl = img.select('SCL');
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  return img.updateMask(ok).divide(10000);
}
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(START, END)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30)).map(maskS2).median();
print('Sentinel-2 scenes used:', ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
  .filterDate(START, END).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30)).size());
var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi = s2.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = s2.normalizedDifference(['B3', 'B11']).rename('mndwi');

// ---- VIIRS night lights (12-month median) -----------------------------------------
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate(ee.Date(END).advance(-12, 'month'), END).select('avg_rad').median().rename('viirs');

// ---- Terrain ---------------------------------------------------------------------
var dem = ee.Image('USGS/SRTMGL1_003').rename('elevation');
var slope = ee.Terrain.slope(dem).rename('slope');

// ---- Land cover / built-up ---------------------------------------------------------
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().rename('landcover');
var builtup = wc.eq(50).rename('builtup');
// exported at 30 m as the share of 10 m built-up pixels (reduceResolution mean)
builtup = builtup.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 64}).reproject({crs: CRS, scale: 30});
var ghsl = ee.ImageCollection('JRC/GHSL/P2023A/GHS_BUILT_S');
var b2000 = ghsl.filter(ee.Filter.eq('system:index', '2000')).first();
var b2020 = ghsl.filter(ee.Filter.eq('system:index', '2020')).first();
var builtChange = b2020.subtract(b2000).divide(10000).rename('builtup_change');  // share of 100 m cell

// ---- Exports: 30 m (VIIRS/GHSL native) so files stay small for GitHub and the hosted app ----
function exp(img, name, scale, type) {
  img = type === 'byte' ? img.toByte() : img.toFloat();
  Export.image.toDrive({image: img.clip(region), description: name, fileNamePrefix: name, folder: FOLDER,
                        region: region, scale: scale, crs: CRS, maxPixels: 1e11});
}
exp(ndvi, 'ndvi', 30);
exp(ndbi, 'ndbi', 30);
exp(mndwi, 'mndwi', 30);
exp(viirs, 'viirs', 463.83);
exp(dem, 'elevation', 30);
exp(slope, 'slope', 30);
exp(builtup, 'builtup', 30);          // 0-1 built-up share of each 30 m cell
exp(wc, 'landcover', 30, 'byte');
exp(builtChange, 'builtup_change', 100);

Map.centerObject(aoi, 11);
Map.addLayer(ndvi.clip(region), {min: -0.2, max: 0.8, palette: ['brown', 'yellow', 'green']}, 'NDVI');
Map.addLayer(viirs.clip(region), {min: 0, max: 40}, 'VIIRS');
Map.addLayer(builtup.selfMask().clip(region), {palette: 'red'}, 'Built-up');
print('Run every task in the Tasks tab, then download the GeoTIFFs to data/features/rasters/.');
print('Record the date range for the data dictionary:', START, END);
