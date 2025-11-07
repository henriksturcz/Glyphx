import React, { useState, useRef, useCallback, useMemo, useEffect } from 'react';

const PALETTES = {
  gameboy: ['#0f380f', '#306230', '#8bac0f', '#9bbc0f'],
  bw: ['#000000', '#ffffff'],
  grayscale4: ['#000000', '#555555', '#aaaaaa', '#ffffff'],
  grayscale8: ['#000000', '#242424', '#484848', '#6d6d6d', '#919191', '#b6b6b6', '#dbdbdb', '#ffffff'],
  retro: ['#000000', '#5f574f', '#c2c3c7', '#fff1e8'],
  cyberpunk: ['#08141e', '#0f2a3f', '#20a4f3', '#1cd7ec'],
  sunset: ['#2d1b2e', '#872341', '#be4a2f', '#ead4aa'],
  vaporwave: ['#01cdfe', '#05ffa1', '#b967ff', '#fffb96'],
  commodore64: ['#000000', '#ffffff', '#880000', '#aaffee', '#cc44cc', '#00cc55', '#0000aa', '#eeee77'],
  cga: ['#000000', '#0000aa', '#00aa00', '#00aaaa', '#aa0000', '#aa00aa', '#aa5500', '#aaaaaa'],
  pico8: ['#000000', '#1D2B53', '#7E2553', '#008751', '#AB5236', '#5F574F', '#C2C3C7', '#FFF1E8']
};

const ALGORITHMS = ['floyd-steinberg', 'jarvis-judice-ninke', 'stucki', 'atkinson', 'burkes', 'sierra', 'sierra-lite', 'ordered', 'threshold', 'random'];

const ERROR_MATRICES = {
  'floyd-steinberg': { matrix: [[0, 0, 7], [3, 5, 1]], divisor: 16 },
  'jarvis-judice-ninke': { matrix: [[0, 0, 0, 7, 5], [3, 5, 7, 5, 3], [1, 3, 5, 3, 1]], divisor: 48 },
  'stucki': { matrix: [[0, 0, 0, 8, 4], [2, 4, 8, 4, 2], [1, 2, 4, 2, 1]], divisor: 42 },
  'atkinson': { matrix: [[0, 0, 1, 1], [1, 1, 1, 0], [0, 1, 0, 0]], divisor: 8 },
  'burkes': { matrix: [[0, 0, 0, 8, 4], [2, 4, 8, 4, 2]], divisor: 32 },
  'sierra': { matrix: [[0, 0, 0, 5, 3], [2, 4, 5, 4, 2], [0, 2, 3, 2, 0]], divisor: 32 },
  'sierra-lite': { matrix: [[0, 0, 2], [1, 1, 0]], divisor: 4 }
};

const generateBayerMatrix = (size) => {
  if (size === 2) return [[0, 2], [3, 1]];
  const smaller = generateBayerMatrix(size / 2);
  const matrix = Array(size).fill(0).map(() => Array(size).fill(0));
  for (let y = 0; y < size / 2; y++) {
    for (let x = 0; x < size / 2; x++) {
      const val = smaller[y][x];
      matrix[y][x] = 4 * val;
      matrix[y][x + size / 2] = 4 * val + 2;
      matrix[y + size / 2][x] = 4 * val + 3;
      matrix[y + size / 2][x + size / 2] = 4 * val + 1;
    }
  }
  return matrix;
};

const findClosestColor = (r, g, b, palette) => {
  let minDist = Infinity;
  let closest = palette[0];
  for (let i = 0; i < palette.length; i++) {
    const color = palette[i];
    const pr = parseInt(color.slice(1, 3), 16);
    const pg = parseInt(color.slice(3, 5), 16);
    const pb = parseInt(color.slice(5, 7), 16);
    const dist = (r - pr) * (r - pr) + (g - pg) * (g - pg) + (b - pb) * (b - pb);
    if (dist < minDist) {
      minDist = dist;
      closest = color;
    }
  }
  return {
    r: parseInt(closest.slice(1, 3), 16),
    g: parseInt(closest.slice(3, 5), 16),
    b: parseInt(closest.slice(5, 7), 16)
  };
};

const preprocessImage = (data, brightness, contrast) => {
  for (let i = 0; i < data.length; i += 4) {
    let r = data[i] + brightness;
    let g = data[i + 1] + brightness;
    let b = data[i + 2] + brightness;
    r = ((r - 128) * contrast + 128);
    g = ((g - 128) * contrast + 128);
    b = ((b - 128) * contrast + 128);
    data[i] = Math.max(0, Math.min(255, r));
    data[i + 1] = Math.max(0, Math.min(255, g));
    data[i + 2] = Math.max(0, Math.min(255, b));
  }
};

const errorDiffusionDither = (imageData, errorMatrix, divisor, palette, serpentine, ditherStrength, brightness, contrast) => {
  const data = imageData.data;
  const width = imageData.width;
  const height = imageData.height;
  preprocessImage(data, brightness, contrast);
  
  for (let y = 0; y < height; y++) {
    const forward = !serpentine || y % 2 === 0;
    const xStart = forward ? 0 : width - 1;
    const xEnd = forward ? width : -1;
    const xStep = forward ? 1 : -1;
    
    for (let x = xStart; x !== xEnd; x += xStep) {
      const i = (y * width + x) * 4;
      const oldR = data[i];
      const oldG = data[i + 1];
      const oldB = data[i + 2];
      const newColor = findClosestColor(oldR, oldG, oldB, palette);
      
      data[i] = newColor.r;
      data[i + 1] = newColor.g;
      data[i + 2] = newColor.b;
      
      const errR = (oldR - newColor.r) * ditherStrength;
      const errG = (oldG - newColor.g) * ditherStrength;
      const errB = (oldB - newColor.b) * ditherStrength;
      
      for (let dy = 0; dy < errorMatrix.length; dy++) {
        for (let dx = 0; dx < errorMatrix[dy].length; dx++) {
          const coefficient = errorMatrix[dy][dx];
          if (coefficient === 0) continue;
          
          const actualDx = forward ? dx - Math.floor(errorMatrix[dy].length / 2) : Math.floor(errorMatrix[dy].length / 2) - dx;
          const nx = x + actualDx;
          const ny = y + dy;
          
          if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            const ni = (ny * width + nx) * 4;
            data[ni] = Math.max(0, Math.min(255, data[ni] + errR * coefficient / divisor));
            data[ni + 1] = Math.max(0, Math.min(255, data[ni + 1] + errG * coefficient / divisor));
            data[ni + 2] = Math.max(0, Math.min(255, data[ni + 2] + errB * coefficient / divisor));
          }
        }
      }
    }
  }
  return imageData;
};

const orderedDither = (imageData, bayerSize, palette, ditherStrength, brightness, contrast) => {
  const data = imageData.data;
  const width = imageData.width;
  const height = imageData.height;
  const matrix = generateBayerMatrix(bayerSize);
  const matrixSize = matrix.length;
  const maxValue = matrixSize * matrixSize;
  
  preprocessImage(data, brightness, contrast);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const threshold = (matrix[y % matrixSize][x % matrixSize] / maxValue - 0.5) * 128 * ditherStrength;
      const r = Math.max(0, Math.min(255, data[i] + threshold));
      const g = Math.max(0, Math.min(255, data[i + 1] + threshold));
      const b = Math.max(0, Math.min(255, data[i + 2] + threshold));
      const newColor = findClosestColor(r, g, b, palette);
      
      data[i] = newColor.r;
      data[i + 1] = newColor.g;
      data[i + 2] = newColor.b;
    }
  }
  return imageData;
};

const thresholdDither = (imageData, threshold, palette, brightness, contrast) => {
  const data = imageData.data;
  const width = imageData.width;
  const height = imageData.height;
  
  preprocessImage(data, brightness, contrast);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const gray = (data[i] + data[i + 1] + data[i + 2]) / 3;
      const value = gray > threshold ? 255 : 0;
      const newColor = findClosestColor(value, value, value, palette);
      
      data[i] = newColor.r;
      data[i + 1] = newColor.g;
      data[i + 2] = newColor.b;
    }
  }
  return imageData;
};

const randomDither = (imageData, palette, ditherStrength, brightness, contrast) => {
  const data = imageData.data;
  const width = imageData.width;
  const height = imageData.height;
  
  preprocessImage(data, brightness, contrast);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const noise = (Math.random() - 0.5) * 128 * ditherStrength;
      const r = Math.max(0, Math.min(255, data[i] + noise));
      const g = Math.max(0, Math.min(255, data[i + 1] + noise));
      const b = Math.max(0, Math.min(255, data[i + 2] + noise));
      const newColor = findClosestColor(r, g, b, palette);
      
      data[i] = newColor.r;
      data[i + 1] = newColor.g;
      data[i + 2] = newColor.b;
    }
  }
  return imageData;
};

const ColorPalettePreview = ({ colors }) => (
  <div className="flex flex-wrap gap-2 mt-2">
    {colors.map((color, i) => (
      <div 
        key={i} 
        className="w-8 h-8 rounded border border-gray-600 transform transition-all duration-300 hover:scale-125 hover:rotate-12 hover:shadow-lg animate-[fadeIn_0.3s_ease-in-out]" 
        style={{ 
          backgroundColor: color,
          animationDelay: `${i * 0.05}s`
        }} 
        title={color} 
      />
    ))}
  </div>
);

const CustomColorEditor = ({ colors, onUpdate, onRemove, onAdd }) => (
  <div className="mb-4 p-4 bg-neutral-900 rounded-lg border border-gray-700 transform transition-all duration-300 hover:border-gray-500 animate-[slideIn_0.4s_ease-out]">
    <label className="block text-sm font-medium mb-2 text-gray-300">Custom Colors</label>
    <div className="space-y-2">
      {colors.map((color, i) => (
        <div key={i} className="flex gap-2 animate-[slideIn_0.3s_ease-out]" style={{ animationDelay: `${i * 0.1}s` }}>
          <input 
            type="color" 
            value={color} 
            onChange={(e) => onUpdate(i, e.target.value)} 
            className="w-12 h-8 rounded cursor-pointer transition-transform duration-200 hover:scale-110" 
          />
          <input 
            type="text" 
            value={color} 
            onChange={(e) => onUpdate(i, e.target.value)} 
            className="flex-1 bg-black border border-gray-700 px-2 rounded text-sm text-white transition-all duration-200 focus:border-white focus:shadow-lg" 
          />
          <button 
            onClick={() => onRemove(i)} 
            className="px-3 bg-neutral-800 hover:bg-neutral-700 rounded text-sm border border-gray-700 transition-all duration-200 hover:scale-105 hover:border-red-500 hover:text-red-400"
          >
            ✕
          </button>
        </div>
      ))}
      <button 
        onClick={onAdd} 
        className="w-full bg-neutral-900 hover:bg-neutral-800 py-2 rounded text-sm border border-gray-700 transition-all duration-300 hover:border-white hover:shadow-lg transform hover:scale-[1.02]"
      >
        Add Color
      </button>
    </div>
  </div>
);

const SettingsPanel = ({ settings, onSettingChange, onUpload, onRandomize, onDownload, hasImage, isProcessing }) => {
  const fileInputRef = useRef(null);
  const palettes = useMemo(() => ({ ...PALETTES, custom: settings.customColors }), [settings.customColors]);
  
  const addCustomColor = () => {
    const randomColor = '#' + Math.floor(Math.random()*16777215).toString(16).padStart(6, '0');
    onSettingChange('customColors', [...settings.customColors, randomColor]);
  };
  
  const removeCustomColor = (index) => {
    onSettingChange('customColors', settings.customColors.filter((_, i) => i !== index));
  };
  
  const updateCustomColor = (index, color) => {
    const newColors = [...settings.customColors];
    newColors[index] = color;
    onSettingChange('customColors', newColors);
  };

  return (
    <div className="bg-black rounded-lg p-6 border border-gray-800 h-[calc(100vh-8rem)] overflow-y-auto animate-[slideInLeft_0.5s_ease-out] hover:border-gray-600 transition-colors duration-300">
      <style>{`
        @keyframes slideInLeft {
          from {
            opacity: 0;
            transform: translateX(-20px);
          }
          to {
            opacity: 1;
            transform: translateX(0);
          }
        }
        @keyframes slideIn {
          from {
            opacity: 0;
            transform: translateY(-10px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
        @keyframes fadeIn {
          from {
            opacity: 0;
            transform: scale(0.8);
          }
          to {
            opacity: 1;
            transform: scale(1);
          }
        }
        @keyframes pulse {
          0%, 100% {
            opacity: 1;
          }
          50% {
            opacity: 0.8;
          }
        }
        @keyframes shimmer {
          0% {
            background-position: -1000px 0;
          }
          100% {
            background-position: 1000px 0;
          }
        }
      `}</style>
      <h2 className="text-xl font-bold mb-4 text-white animate-[fadeIn_0.6s_ease-in-out]">Settings</h2>
      
      <div className="mb-4 animate-[slideIn_0.4s_ease-out]">
        <input type="file" ref={fileInputRef} onChange={onUpload} accept="image/*" className="hidden" />
        <button 
          onClick={() => fileInputRef.current.click()} 
          className="w-full bg-white text-black font-bold py-3 px-4 rounded-lg hover:bg-gray-200 transition-all duration-300 transform hover:scale-[1.02] hover:shadow-2xl active:scale-95"
        >
          Select Image
        </button>
      </div>

      <button 
        onClick={onRandomize} 
        disabled={!hasImage} 
        className="w-full bg-neutral-900 text-white font-bold py-2 px-4 rounded-lg hover:bg-neutral-800 transition-all duration-300 mb-4 disabled:opacity-50 disabled:cursor-not-allowed border border-gray-800 hover:border-gray-600 transform hover:scale-[1.02] hover:shadow-lg active:scale-95 animate-[slideIn_0.5s_ease-out]"
      >
        Randomize
      </button>

      <div className="mb-4 animate-[slideIn_0.6s_ease-out]">
        <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Dithering Algorithm</label>
        <select 
          value={settings.algorithm} 
          onChange={(e) => onSettingChange('algorithm', e.target.value)} 
          className="w-full bg-black border border-gray-700 rounded-lg text-white px-3 py-2 focus:outline-none focus:ring-2 focus:ring-white transition-all duration-300 hover:border-gray-500 cursor-pointer"
        >
          <optgroup label="Error Diffusion">
            <option value="floyd-steinberg">Floyd-Steinberg</option>
            <option value="jarvis-judice-ninke">Jarvis-Judice-Ninke</option>
            <option value="stucki">Stucki</option>
            <option value="atkinson">Atkinson</option>
            <option value="burkes">Burkes</option>
            <option value="sierra">Sierra</option>
            <option value="sierra-lite">Sierra Lite</option>
          </optgroup>
          <optgroup label="Pattern Based">
            <option value="ordered">Ordered (Bayer)</option>
            <option value="threshold">Threshold</option>
            <option value="random">Random</option>
          </optgroup>
        </select>
      </div>

      <div className="mb-4 animate-[slideIn_0.7s_ease-out]">
        <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Color Palette</label>
        <select 
          value={settings.palette} 
          onChange={(e) => onSettingChange('palette', e.target.value)} 
          className="w-full bg-black border border-gray-700 text-white rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-white transition-all duration-300 hover:border-gray-500 cursor-pointer"
        >
          <option value="gameboy">Game Boy Classic</option>
          <option value="bw">Black & White</option>
          <option value="grayscale4">Grayscale 4</option>
          <option value="grayscale8">Grayscale 8</option>
          <option value="retro">Retro</option>
          <option value="cyberpunk">Cyberpunk</option>
          <option value="sunset">Sunset</option>
          <option value="vaporwave">Vaporwave</option>
          <option value="commodore64">Commodore 64</option>
          <option value="cga">CGA</option>
          <option value="pico8">Pico-8</option>
          <option value="custom">Custom</option>
        </select>
        
        <ColorPalettePreview colors={palettes[settings.palette]} />
      </div>

      {settings.palette === 'custom' && (
        <CustomColorEditor 
          colors={settings.customColors} 
          onUpdate={updateCustomColor} 
          onRemove={removeCustomColor} 
          onAdd={addCustomColor} 
        />
      )}

      <div className="mb-4 animate-[slideIn_0.8s_ease-out]">
        <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Dither Strength: {settings.ditherStrength.toFixed(2)}</label>
        <input 
          type="range" 
          min="0" 
          max="2" 
          step="0.1" 
          value={settings.ditherStrength} 
          onChange={(e) => onSettingChange('ditherStrength', parseFloat(e.target.value))} 
          className="w-full transition-all duration-200 hover:scale-[1.02] cursor-pointer" 
        />
      </div>

      <div className="mb-4 animate-[slideIn_0.9s_ease-out]">
        <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Contrast: {settings.contrast.toFixed(2)}</label>
        <input 
          type="range" 
          min="0.5" 
          max="2" 
          step="0.1" 
          value={settings.contrast} 
          onChange={(e) => onSettingChange('contrast', parseFloat(e.target.value))} 
          className="w-full transition-all duration-200 hover:scale-[1.02] cursor-pointer" 
        />
      </div>

      <div className="mb-4 animate-[slideIn_1s_ease-out]">
        <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Brightness: {settings.brightness}</label>
        <input 
          type="range" 
          min="-50" 
          max="50" 
          step="5" 
          value={settings.brightness} 
          onChange={(e) => onSettingChange('brightness', parseInt(e.target.value))} 
          className="w-full transition-all duration-200 hover:scale-[1.02] cursor-pointer" 
        />
      </div>

      {settings.algorithm === 'threshold' && (
        <div className="mb-4 animate-[slideIn_0.3s_ease-out]">
          <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Threshold: {settings.threshold}</label>
          <input 
            type="range" 
            min="0" 
            max="255" 
            value={settings.threshold} 
            onChange={(e) => onSettingChange('threshold', parseInt(e.target.value))} 
            className="w-full transition-all duration-200 hover:scale-[1.02] cursor-pointer" 
          />
        </div>
      )}

      {settings.algorithm === 'ordered' && (
        <div className="mb-4 animate-[slideIn_0.3s_ease-out]">
          <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Bayer Matrix: {settings.bayerSize}x{settings.bayerSize}</label>
          <select 
            value={settings.bayerSize} 
            onChange={(e) => onSettingChange('bayerSize', parseInt(e.target.value))} 
            className="w-full bg-black border border-gray-700 rounded-lg px-3 py-2 text-white transition-all duration-300 hover:border-gray-500 cursor-pointer"
          >
            <option value="2">2x2</option>
            <option value="4">4x4</option>
            <option value="8">8x8</option>
          </select>
        </div>
      )}

      {ERROR_MATRICES[settings.algorithm] && (
        <div className="mb-4 flex items-center animate-[slideIn_0.3s_ease-out]">
          <input 
            type="checkbox" 
            id="serpentine" 
            checked={settings.serpentine} 
            onChange={(e) => onSettingChange('serpentine', e.target.checked)} 
            className="mr-2 cursor-pointer transition-transform duration-200 hover:scale-110" 
          />
          <label htmlFor="serpentine" className="text-sm text-gray-300 transition-colors duration-200 hover:text-white cursor-pointer">Serpentine Scanning</label>
        </div>
      )}

      <div className="mb-4 animate-[slideIn_1.1s_ease-out]">
        <label className="block text-sm font-medium mb-2 text-gray-300 transition-colors duration-200 hover:text-white">Scale: {(settings.scale * 100).toFixed(0)}%</label>
        <input 
          type="range" 
          min="0.25" 
          max="2" 
          step="0.25" 
          value={settings.scale} 
          onChange={(e) => onSettingChange('scale', parseFloat(e.target.value))} 
          className="w-full transition-all duration-200 hover:scale-[1.02] cursor-pointer" 
        />
      </div>

      {hasImage && (
        <button 
          onClick={onDownload} 
          disabled={isProcessing} 
          className="w-full bg-white text-black font-bold py-3 px-4 rounded-lg hover:bg-gray-200 transition-all duration-300 disabled:opacity-50 transform hover:scale-[1.02] hover:shadow-2xl active:scale-95 animate-[slideIn_1.2s_ease-out]"
        >
          {isProcessing ? 'Processing...' : 'Download'}
        </button>
      )}
    </div>
  );
};

const PreviewCanvas = ({ canvasRef, hasImage }) => (
  <div className="bg-black rounded-lg p-6 border border-gray-800 h-[calc(100vh-8rem)] animate-[slideInRight_0.5s_ease-out] hover:border-gray-600 transition-colors duration-300">
    <style>{`
      @keyframes slideInRight {
        from {
          opacity: 0;
          transform: translateX(20px);
        }
        to {
          opacity: 1;
          transform: translateX(0);
        }
      }
      @keyframes float {
        0%, 100% {
          transform: translateY(0px);
        }
        50% {
          transform: translateY(-10px);
        }
      }
    `}</style>
    <h2 className="text-xl font-bold mb-4 text-white animate-[fadeIn_0.6s_ease-in-out]">Preview</h2>
    <div className="flex items-center justify-center bg-neutral-950 rounded-lg p-4 h-[calc(100%-3rem)] overflow-auto transition-all duration-300 hover:bg-neutral-900">
      {hasImage ? (
        <canvas 
          ref={canvasRef} 
          className="max-w-full max-h-full border border-gray-800 rounded transition-all duration-300 hover:border-gray-600 hover:shadow-2xl animate-[fadeIn_0.8s_ease-in-out]" 
          style={{ imageRendering: 'pixelated' }} 
        />
      ) : (
        <div className="text-center text-gray-600 animate-[float_3s_ease-in-out_infinite]">
          <svg className="mx-auto h-24 w-24 mb-4 transition-transform duration-300 hover:scale-110" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
          </svg>
          <p className="text-lg">Upload an image to start</p>
        </div>
      )}
    </div>
  </div>
);

function App() {
  const [originalImage, setOriginalImage] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [settings, setSettings] = useState({
    algorithm: 'floyd-steinberg',
    palette: 'gameboy',
    customColors: ['#000000', '#ffffff'],
    threshold: 128,
    scale: 1,
    serpentine: true,
    ditherStrength: 1.0,
    contrast: 1.0,
    brightness: 0,
    bayerSize: 4
  });
  
  const canvasRef = useRef(null);
  const processingTimeoutRef = useRef(null);

  const handleSettingChange = useCallback((key, value) => {
    setSettings(prev => ({ ...prev, [key]: value }));
  }, []);

  const processImage = useCallback((img) => {
    if (!img && !originalImage) return;
    const imageToProcess = img || originalImage;
    setIsProcessing(true);
    
    if (processingTimeoutRef.current) clearTimeout(processingTimeoutRef.current);
    
    processingTimeoutRef.current = setTimeout(() => {
      requestAnimationFrame(() => {
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        canvas.width = imageToProcess.width * settings.scale;
        canvas.height = imageToProcess.height * settings.scale;
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(imageToProcess, 0, 0, canvas.width, canvas.height);
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        
        const palette = settings.palette === 'custom' ? settings.customColors : PALETTES[settings.palette];
        
        let dithered;
        if (ERROR_MATRICES[settings.algorithm]) {
          const { matrix, divisor } = ERROR_MATRICES[settings.algorithm];
          dithered = errorDiffusionDither(imageData, matrix, divisor, palette, settings.serpentine, settings.ditherStrength, settings.brightness, settings.contrast);
        } else if (settings.algorithm === 'ordered') {
          dithered = orderedDither(imageData, settings.bayerSize, palette, settings.ditherStrength, settings.brightness, settings.contrast);
        } else if (settings.algorithm === 'threshold') {
          dithered = thresholdDither(imageData, settings.threshold, palette, settings.brightness, settings.contrast);
        } else if (settings.algorithm === 'random') {
          dithered = randomDither(imageData, palette, settings.ditherStrength, settings.brightness, settings.contrast);
        }
        
        ctx.putImageData(dithered, 0, 0);
        setIsProcessing(false);
      });
    }, 100);
  }, [originalImage, settings]);

  const handleImageUpload = useCallback((e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (event) => {
        const img = new Image();
        img.onload = () => {
          setOriginalImage(img);
          processImage(img);
        };
        img.src = event.target.result;
      };
      reader.readAsDataURL(file);
    }
  }, [processImage]);

  const randomizeSettings = useCallback(() => {
    const paletteKeys = Object.keys(PALETTES);
    setSettings(prev => ({
      ...prev,
      algorithm: ALGORITHMS[Math.floor(Math.random() * ALGORITHMS.length)],
      palette: paletteKeys[Math.floor(Math.random() * paletteKeys.length)],
      ditherStrength: Math.random() * 1.5 + 0.5,
      contrast: Math.random() * 1.5 + 0.5,
      brightness: Math.floor(Math.random() * 60) - 30,
      serpentine: Math.random() > 0.5
    }));
  }, []);

  const downloadImage = useCallback(() => {
    const canvas = canvasRef.current;
    const link = document.createElement('a');
    link.download = `dithered-${settings.algorithm}-${Date.now()}.png`;
    link.href = canvas.toDataURL();
    link.click();
  }, [settings.algorithm]);

  useEffect(() => {
    if (originalImage) {
      processImage();
    }
  }, [settings.algorithm, settings.palette, settings.threshold, settings.scale, settings.serpentine, settings.ditherStrength, settings.contrast, settings.brightness, settings.bayerSize, settings.customColors]);

  return (
    <div className="min-h-screen bg-black text-white p-4">
      <div className="max-w-[1920px] mx-auto">
        <header className="text-center mb-4 animate-[fadeIn_0.8s_ease-in-out]">
          <h1 className="text-4xl font-bold text-white transition-all duration-300 hover:scale-105 hover:tracking-wider">GLYPHX</h1>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-1">
            <SettingsPanel 
              settings={settings} 
              onSettingChange={handleSettingChange}
              onUpload={handleImageUpload}
              onRandomize={randomizeSettings}
              onDownload={downloadImage}
              hasImage={!!originalImage}
              isProcessing={isProcessing}
            />
          </div>

          <div className="lg:col-span-2">
            <PreviewCanvas canvasRef={canvasRef} hasImage={!!originalImage} />
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;