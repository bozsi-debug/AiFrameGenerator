Texture2D<float4> Source : register(t0);
RWTexture2D<uint> Result : register(u0);

cbuffer Settings : register(b0)
{
    uint Width, Height, RowDepth, ColumnDepth;
    uint SideInset, TopInset, RowTiles, RowTileCount;
    uint GuardTileCount, GuardDispatchWidth, Padding0, Padding1;
};

bool Visible(int2 p)
{
    // Include limited-range black, even if it was captured without a range conversion.
    const float black = 16.5 / 255.0;
    return any(Source.Load(int3(p, 0)).rgb > black);
}

groupshared uint Counts[64];

// Every pixel in each candidate row and column contributes. Even a small subtitle or icon within
// an otherwise black strip can therefore prevent detection of that strip as a bar.
[numthreads(64, 1, 1)]
void Measure(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    bool rows = group.y == 0;
    uint depth = rows ? RowDepth : ColumnDepth;
    if (group.x >= 2 * depth) return;
    uint length = rows ? Width : Height;
    uint crossLength = rows ? Height : Width;
    uint coordinate = group.x < depth ? group.x : crossLength - 2 * depth + group.x;
    uint count = 0;
    for (uint along = lane; along < length; along += 64)
        count += Visible(rows ? int2(along, coordinate) : int2(coordinate, along)) ? 1 : 0;
    Counts[lane] = count;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        if (lane < stride) Counts[lane] += Counts[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) Result[uint2(coordinate, group.y)] = Counts[0];
}

groupshared uint Occupied;

// While auto crop is active, guard the exact discarded strips in the frame about to be drawn.
// This needs no CPU readback. The renderer can keep a newly arriving caption or control immediately.
[numthreads(32, 8, 1)]
void Guard(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID, uint flatLane : SV_GroupIndex)
{
    uint flatTile = group.x + group.y * GuardDispatchWidth;
    if (flatTile >= GuardTileCount) return;
    bool rows = flatTile < RowTileCount;
    uint tile = rows ? flatTile : flatTile - RowTileCount;
    uint tilesWide = rows ? RowTiles : (2 * SideInset + 31) / 32;
    uint x = (tile % tilesWide) * 32 + lane.x;
    uint y = (tile / tilesWide) * 16 + lane.y;
    uint w = rows ? Width : 2 * SideInset;
    uint h = rows ? 2 * TopInset : Height - 2 * TopInset;
    if (flatLane == 0) Occupied = 0;
    GroupMemoryBarrierWithGroupSync();

    if (x < w)
    {
        uint sourceX = rows || x < SideInset ? x : Width - 2 * SideInset + x;
        [unroll]
        for (uint dy = 0; dy < 16; dy += 8)
        {
            uint row = y + dy;
            if (row < h)
            {
                uint sourceY = rows ? (row < TopInset ? row : Height - 2 * TopInset + row) : TopInset + row;
                if (Visible(int2(sourceX, sourceY))) InterlockedOr(Occupied, 1);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (flatLane == 0 && Occupied != 0) InterlockedOr(Result[uint2(0, 0)], 1);
}
