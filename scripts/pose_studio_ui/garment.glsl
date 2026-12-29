uniform bool dressed;
uniform sampler2D printAtlas;
uniform float avatarTiles;
uniform bvec4 bodyMask;
uniform bool gnmBody;
uniform bool legacyArmCut;

// Coordinates are millimetres in the unposed mesh, relative to its centre line.
vec3 surfaceTint(vec3 p, vec3 skinColor) {
    if (legacyArmCut) {
        if (p.x < 0.) discard;
        return skinColor;
    }
    if (gnmBody) {
        float x = abs(p.x), y = p.y;
        int region = y > 1480. ? 0 : (x > 200. && y > 720. ? 2 : (y < 1000. ? 3 : 1));
        if (!bodyMask[region]) discard;
        if (y > 9000.) {
            float r = length(vec2(p.x, y - 10000.));
            return r < 2.6 ? vec3(.04) : r < 5.5 ? vec3(.19,.28,.27) : vec3(.88,.86,.82);
        }
        float collar = 1465. - 43. * (1. - smoothstep(0., 84., x));
        if (x < 265. && y > 1000. && y < collar)
            return y > collar-10. || x > 255. ? vec3(.12,.29,.32) : vec3(.20,.43,.47);
        if (x < 295. && y > 620. && y <= 1000.)
            return y > 968. || y < 636. ? vec3(.11,.15,.20) : vec3(.21,.26,.32);
        return vec3(.86,.66,.54);
    }
    if (avatarTiles > 0.0) {
        float tile = floor(p.z + .5);
        vec2 origin = vec2(mod(tile, avatarTiles), floor(tile / avatarTiles));
        vec2 uv = (origin + .002 + .996 * fract(p.xy)) / avatarTiles;
        vec4 base = texture(printAtlas, uv);
        if (base.a < .5) discard;
        return base.rgb;
    }
    bool arm = abs(p.x) > (p.z < 1125.0 ? 350.0 : 160.0);
    int region = p.z > 1570.0 ? 0 : arm ? 2 : p.z < 1125.0 ? 3 : 1;
    if (!bodyMask[region]) discard;
    if (p.y > 9000.0) {
        float r = length(vec2(abs(p.x) - 29.0, p.z - 1703.0));
        return r < 2.7 ? vec3(.07) : r < 5.9 ? vec3(.29,.20,.14) : vec3(.87,.83,.79);
    }
    if (abs(p.x) > 300.0 || p.z > 1125.0 || p.z < 695.0) return skinColor;
    vec3 graphite = vec3(.18, .215, .275);
    vec3 crimson = vec3(.81, .08, .20);
    vec3 fabric = p.z > 1077.0 ? vec3(.095, .115, .16) : graphite;
    if (p.z < 714.0) fabric = vec3(.11, .14, .19);
    if (abs(p.z - 1077.0) < 2.0 || abs(p.z - 714.0) < 2.0) fabric = crimson;
    if (abs(p.x) > 145.0 && abs(p.y - 126.0) < 12.0 && p.z < 1077.0) fabric = crimson;
    if (p.y < 100.0) {
        vec2 uv = vec2(p.x / 300.0 + .5, (1125.0 - p.z) / 450.0);
        vec4 ink = texture(printAtlas, uv);
        fabric = mix(fabric, ink.rgb, ink.a);
    }
    return fabric;
}
