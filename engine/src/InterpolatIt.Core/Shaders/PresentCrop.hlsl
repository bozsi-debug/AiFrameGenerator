Texture2D<float4> Source : register(t0);
Texture2D<uint> OccupiedBar : register(t1);
SamplerState LinearClamp : register(s0);

struct Mapping
{
    float4 Destination;
    float4 Source;
};

cbuffer Settings : register(b0)
{
    Mapping Preferred;
    Mapping Fallback;
    float2 InvSize;
    uint GuardEnabled;
    uint Padding;
};

float4 main(float4 position : SV_Position) : SV_Target
{
    Mapping map = Preferred;
    if (GuardEnabled != 0 && OccupiedBar.Load(int3(0, 0, 0)) != 0) map = Fallback;
    float2 uv = (position.xy - map.Destination.xy) / map.Destination.zw;
    if (any(uv < 0.0) || any(uv >= 1.0)) return float4(0, 0, 0, 1);

    float2 samplePixel = map.Source.xy + clamp(uv * map.Source.zw, 0.5, map.Source.zw - 0.5);
    return Source.SampleLevel(LinearClamp, samplePixel * InvSize, 0);
}
