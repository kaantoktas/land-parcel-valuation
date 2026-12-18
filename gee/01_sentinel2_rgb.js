/**** Google Earth Engine Code Editor script (code.earthengine.google.com)
 * Step 1: show a recent Sentinel-2 RGB image of the study area and annotate its date.
 * Edit ILCE / IL below. Take a screenshot of the map + console output for the report.
 ****/
var IL = 'Karabuk';           // province name as in FAO GAUL (no Turkish characters)
var ILCE = 'Karabuk';         // district name (ADM2_NAME)

var districts = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM0_NAME', 'Turkey'))
  .filter(ee.Filter.eq('ADM1_NAME', IL));
print('Districts of the province (check the exact ADM2_NAME):', districts.aggregate_array('ADM2_NAME'));
var aoi = districts.filter(ee.Filter.eq('ADM2_NAME', ILCE));
// Alternatively draw a polygon with the geometry tools and use: var aoi = ee.FeatureCollection(geometry);

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate(ee.Date(Date.now()).advance(-120, 'day'), ee.Date(Date.now()))
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
  .sort('CLOUDY_PIXEL_PERCENTAGE');
var img = ee.Image(s2.first());
var date = ee.Date(img.get('system:time_start')).format('YYYY-MM-dd');
print('Sentinel-2 image id:', img.get('system:index'));
print('Sentinel-2 IMAGE DATE (write this in config.yaml and the report):', date);
print('Cloud %:', img.get('CLOUDY_PIXEL_PERCENTAGE'));

Map.centerObject(aoi, 11);
Map.addLayer(img.clip(aoi.geometry().buffer(2000)), {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000, gamma: 1.2},
             'Sentinel-2 RGB');
Map.addLayer(ee.Image().byte().paint(aoi, 1, 2), {palette: 'yellow'}, 'Study area (' + ILCE + ')');

// Date annotation on the map
date.evaluate(function (d) {
  var label = ui.Label('Sentinel-2 L2A true colour (B4/B3/B2) – image date: ' + d + ' – ' + ILCE + ', ' + IL,
    {fontWeight: 'bold', fontSize: '14px', padding: '6px', backgroundColor: 'rgba(255,255,255,0.85)'});
  Map.add(ui.Panel([label], null, {position: 'top-center'}));
});

// Export the study-area boundary (put it in data/features/vectors/study_area.geojson)
Export.table.toDrive({collection: aoi, description: 'study_area', fileFormat: 'GeoJSON'});
// Export the RGB quick-look (optional, for the report)
Export.image.toDrive({image: img.select(['B4', 'B3', 'B2']).clip(aoi), description: 's2_rgb', region: aoi.geometry(),
                      scale: 10, crs: 'EPSG:32636', maxPixels: 1e10});
