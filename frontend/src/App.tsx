import React, { useState } from 'react';

// Import your page components and the sidebar from their correct locations
import SideBar from './components/SideBar';
import About from './pages/About';
import SkinCancer from './pages/Skin-Cancer';
import DiabeticRetinopathy from './pages/Diabetic-Retinopathy';

// Define the possible page names to be used across the application
export type Page = 'About' | 'Skin Cancer' | 'Diabetic Retinopathy';

const App: React.FC = () => {
  const [currentPage, setCurrentPage] = useState<Page>('Skin Cancer');
  const [isSidebarOpen, setSidebarOpen] = useState(true);

  // Function to render the correct page based on the current state
  const renderPage = () => {
    switch (currentPage) {
      case 'About':
        return <About />;
      case 'Skin Cancer':
        return <SkinCancer />;
      case 'Diabetic Retinopathy':
        return <DiabeticRetinopathy />;
      default:
        // Default to the main analysis page
        return <SkinCancer />;
    }
  };

  return (
    // This div now controls the main background and overall layout
    <div className="bg-gray-900 min-h-screen text-gray-200 font-sans">
      <SideBar
        currentPage={currentPage}
        onNavigate={setCurrentPage}
        isOpen={isSidebarOpen}
        setIsOpen={setSidebarOpen}
      />

      {/* The main content area adjusts its margin based on the sidebar's state */}
      <main className={`transition-all duration-300 ease-in-out ${isSidebarOpen ? 'lg:ml-64' : 'ml-0'}`}>
        {renderPage()}
      </main>
    </div>
  );
};

export default App;

