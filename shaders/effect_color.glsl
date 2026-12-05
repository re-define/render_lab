layout(set=0,binding=SCENE_COLOR_BINDING,std430) buffer SceneColor { vec4 pixels[]; };
vec3 loadSceneColor(uint index) { return pixels[index].rgb; }
void storeSceneColor(uint index, vec3 rgb) { pixels[index]=vec4(rgb,1.); }
vec3 authoredColor(vec3 srgb) { return pow(max(srgb,0.),vec3(2.2)); }
